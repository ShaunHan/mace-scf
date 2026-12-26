"""The minimum of the energy of the responses without a matrix of the charges: the Newton steps of
PotentialResponse.minimum, with their linear equations solved by conjugate gradients on the charges and multipoles
together. The Hessian of the electrostatic energy acts on a vector through the plane waves (Kernel), so that a step
costs as many numbers as the atoms and plane waves of a frame, not their cubes."""
import logging

import torch
from torch.nn import functional as F

from .fourier_space import (amplitude_spectrum, component_orders, conduction_modes, conduction_projection,
                            conduction_samples, moment_projection, phase_factors)

# residual of the conjugate gradients, of the size of their right hand side: of a Newton step, and of the last step,
# which carries the derivatives of the minimum
STEP_TOLERANCE, LAST_TOLERANCE = 1.e-4, 1.e-9
# most iterations of the conjugate gradients of a step, and most solves on the mesh of the linear solves for what the
# solves before them leave on the mesh of the energy
SOLVER_ITERATIONS, REFINEMENTS = 2000, 8
# plane waves, half of them, whose part of the Hessian the preconditioner inverts exactly, and the most numbers
# (graphs x plane waves x rows) of their table
PRECONDITIONER_MODES, PRECONDITIONER_SIZE = 512, 2**27
# change of the slopes of the responses, of their size, at which the preconditioner is factorized again
PRECONDITIONER_DRIFT = .2


class Kernel:
    """Hessian K of the electrostatic energy in the charges of the atoms, the charges of the first states atoms'
    conduction states (FourierSpace.conduction_sites) and the multipole coefficients of order l >= 1, rows (component,
    atom) as in FourierSpace.multipole_terms with the conduction states after the charges. K m is two transforms
    between the atoms and the plane waves, and the dipole of a slab. With growth (graphs, states), K has the band
    opening that grows with the carriers of every atom, the charge of its states less that of its conduction states:
    growth/2 times the carriers, on the one and against the other (PotentialResponse.minimum)."""

    def __init__(self, space, states=0, growth=None):
        self.space, self.states, self.growth = space, states, growth
        size, count = space.size, space.num_moments
        re, im = phase_factors(space.max_l, -1., space.k)
        shape = space.smooth[..., None]*space.harmonics[..., :count]
        self.projection = shape*re, -shape*im
        self.density = tuple(kernel[..., :count] for kernel in space.kernels)
        self.scales = space.k.new_tensor([(-space.width)**l for l in component_orders(space.max_l)])
        # as in moment_kernels, without the mean of the charges of an isolated system: it shifts every level by the
        # same amount, which the multiplier of the total charge takes
        self.coulomb = (-space.poisson*(space.k.square().sum(-1) > 0.))[..., None]
        present, dipole = [space.present], [space.zn]
        if states:
            present.append(space.conduction_mask)
            dipole.append(space.zn[:, :states]*space.conduction_mask)
        if count > 1:
            present.append(space.present.repeat(1, count-1))
            normal = (space.width*space.normal)[..., None].expand(-1, -1, size)
            dipole.append(F.pad(normal, (0, 0, 0, count-4)).flatten(1))
        self.present = torch.cat(present, 1)
        # dipole normal to a slab of every row
        self.dipole = torch.cat(dipole, 1)*self.present
        self.rows = self.present.shape[1]

    def __call__(self, m, detach=False, solver=False):
        """K m for the columns of m (graphs, rows, columns). With detach, at positions held: a fixed linear map,
        differentiated by m alone. With solver, that on the mesh of the linear solves (FourierSpace.to_modes)."""
        space, states = self.space, self.states
        size, count = space.size, space.num_moments
        graphs, _, columns = m.shape
        m = m*self.present[..., None]
        atoms = torch.cat((m[:, :size], m[:, size+states:]), 1).view(graphs, count, size, columns)
        cosine, sine = space.to_modes(atoms.transpose(1, 2).reshape(graphs, size, count*columns), detach, solver)
        cosine, sine = cosine.unflatten(-1, (count, columns)), sine.unflatten(-1, (count, columns))
        kr, ki = (kernel[..., None] for kernel in self.density)
        real, imag = (kr*cosine+ki*sine).sum(2), (ki*cosine-kr*sine).sum(2)
        if states:
            wide = conduction_modes(m[:, size:size+states], space, detach, solver)
            real, imag = real+wide[0], imag+wide[1]
        # the potential modes of the density modes, and the energy they give every coefficient (moment_projection)
        real, imag = self.coulomb*real, self.coulomb*imag
        a, b = (shape[..., None] for shape in self.projection)
        vr, vi = real[:, :, None], imag[:, :, None]
        sampled = space.to_atoms((vr*a+vi*b).flatten(2), (vr*b-vi*a).flatten(2), detach, solver)
        sampled = sampled.unflatten(-1, (count, columns))*self.scales[:, None]
        parts = [sampled[:, :, 0]]
        if states:
            parts.append(conduction_samples(real, imag, space, detach, solver))
        parts.append(sampled[:, :, 1:].transpose(1, 2).flatten(1, 2))
        dipole = (self.dipole.detach() if detach or solver else self.dipole)[..., None]
        product = torch.cat(parts, 1)+space.slab_factor[:, None, None]*dipole*(dipole*m).sum(1, keepdim=True)
        if self.growth is not None:
            half = .5*(self.growth.detach() if detach or solver else self.growth)[..., None]
            wider = half*(m[:, :states]-m[:, size:size+states])
            product = product+torch.cat((F.pad(wider, (0, 0, 0, size-states)),
                                         F.pad(-wider, (0, 0, 0, self.rows-size-states))), 1)
        return product*self.present[..., None]


class LowModes:
    """Preconditioner of 1 + D K D, D^2 the slopes of the responses: the exact inverse of 1 + D K' D, K' the part of K
    of the plane waves of largest weight, the long waves, and of the dipole of a slab. These are the part of K that
    grows with the size of a frame; with K' = Z^T Z, Z a row for every such wave, the inverse is
    1 - D Z^T (1 + Z D^2 Z^T)^-1 Z D, positive for any slopes. The diagonal L of the growth of the band openings
    (Kernel.growth) is inverted with it: 1 + D (K' + L) D = W (1 + D' K' D') W, W^2 = 1 + D^2 L and D' = D / W."""

    def __init__(self, space, kernel, modes=PRECONDITIONER_MODES, size=PRECONDITIONER_SIZE):
        states, count, half = kernel.states, space.num_moments, space.half_count
        graphs, rows = kernel.present.shape
        number = max(0, min(int(modes), half, int(size)//max(1, 2*graphs*rows)))
        weight = 2*space.half_mask*space.smooth[:, :half].square()*-space.poisson[:, :half]/space.volume[:, None]
        # the cut off interaction of a wire has waves of negative weight, which stay out of K'
        weight, chosen = weight.detach().clamp_min(0.).topk(number, dim=1)

        def low(values):
            return values[:, :half].detach().gather(1, chosen.reshape(graphs, number, *[1]*(values.ndim-2)).expand(
                -1, -1, *values.shape[2:]))
        phase = torch.einsum('gkc,gnc->gkn', low(space.k), space.packed.detach())
        co, si = (phase.cos()*space.present[:, None])[:, :, None], (phase.sin()*space.present[:, None])[:, :, None]
        re, im = (factor[:, None] for factor in phase_factors(space.max_l, -1., space.k))
        scales = space.k.new_tensor([space.width**l for l in component_orders(space.max_l)])
        shape = (low(space.harmonics[..., :count])*scales)[..., None]
        # the modes of the coefficients (moment_modes), (waves, component, atom)
        waves = torch.cat((shape*(re*co+im*si), shape*(im*co-re*si)), 1)
        parts = [waves[:, :, 0]]
        if states:
            form = low(space.conduction_form)
            if space.mesh is not None:
                form = form@space.attrs[:, :states].transpose(1, 2)
            form = form*space.conduction_mask[:, None]
            parts.append(waves[:, :, 0, :states]*torch.cat((form, form), 1))
        parts.append(waves[:, :, 1:].flatten(2))
        table = torch.cat(parts, -1)*torch.cat((weight, weight), 1).sqrt()[..., None]
        self.table = torch.cat((table, (space.slab_factor.sqrt()[:, None]*kernel.dipole.detach())[:, None]), 1)
        self.local = None
        if kernel.growth is not None:
            wider = .5*kernel.growth.detach()
            self.local = torch.cat((F.pad(wider, (0, space.size-states)),
                                    F.pad(wider, (0, rows-space.size-states))), 1)
        self.slopes = self.root = self.cholesky = self.scale = None

    def factor(self, slopes):
        """Sets the slopes D^2 (graphs, rows) of the responses. Slopes within PRECONDITIONER_DRIFT of those of the last
        factorization keep it: the inverse of 1 + D K' D at the earlier slopes preconditions as well."""
        if self.slopes is not None and bool(((slopes-self.slopes).abs() <= PRECONDITIONER_DRIFT*self.slopes).all()):
            return
        self.slopes = slopes
        if self.local is not None:
            self.scale = (1.+slopes*self.local).rsqrt()[..., None]
            slopes = slopes*self.scale.squeeze(-1).square()
        self.root = slopes.sqrt()[..., None]
        gram = (self.table*slopes[:, None])@self.table.transpose(1, 2)
        gram.diagonal(dim1=1, dim2=2).add_(1.)
        self.cholesky = torch.linalg.cholesky(gram)

    def __call__(self, v):
        if self.scale is not None:
            v = self.scale*v
        solved = torch.cholesky_solve(self.table@(self.root*v), self.cholesky)
        v = v-self.root*(solved.transpose(1, 2)@self.table).transpose(1, 2)
        return v if self.scale is None else self.scale*v


def conjugate_gradients(operator, b, preconditioner, tolerance, start=None, size=None, limit=SOLVER_ITERATIONS):
    """Solves A x = b for every column of b (graphs, rows, columns), A = operator symmetric and positive, by
    preconditioned conjugate gradients, to a residual of tolerance of the size of b, or of size (graphs, columns).
    Returns x and the iterations."""
    if start is None:
        x, r = torch.zeros_like(b), b
    else:
        x, r = start, b-operator(start)
    z = preconditioner(r)
    p, rz = z, (r*z).sum(1)
    bound = tolerance*(torch.linalg.vector_norm(b, dim=1) if size is None else size)
    for iteration in range(limit):
        active = torch.linalg.vector_norm(r, dim=1) > bound
        if not bool(active.any()):
            return x, iteration
        # the columns that some graph has yet to solve
        open_columns = active.any(0)
        ap = torch.zeros_like(p)
        ap[..., open_columns] = operator(p[..., open_columns])
        curvature = (p*ap).sum(1)
        if bool((active & ~(curvature > 0.)).any()):
            raise ArithmeticError('The energy of the responses is not convex: the conjugate gradients of the iterative '
                                  'minimum met a direction without curvature. Use newton_linear_solver direct')
        alpha = torch.where(active, rz/torch.where(active, curvature, 1.), 0.)
        x, r = x+alpha[:, None]*p, r-alpha[:, None]*ap
        z = preconditioner(r)
        next_rz = (r*z).sum(1)
        p = z+torch.where(active, next_rz/torch.where(active, rz, 1.), 0.)[:, None]*p
        rz = next_rz
    logging.warning(f'Conjugate gradients of the iterative minimum stopped after {limit} iterations with a residual of '
                    f'{float((torch.linalg.vector_norm(r, dim=1)/bound.clamp_min(1.e-300)).max())*tolerance:.2e} of '
                    f'the right hand side')
    return x, limit


def fixed_solve(solve):
    """The linear map b -> A^-1 b of a symmetric A held fixed, as a function differentiable to any order: its
    derivative is the map itself."""
    class Solve(torch.autograd.Function):
        @staticmethod
        def forward(ctx, b):
            return solve(b)

        @staticmethod
        def backward(ctx, grad):
            return Solve.apply(grad)
    return Solve.apply


def minimum(model, response, space, charge, reach=None, thermal=None, electrons=None, training=False,
            consumed=False):
    """PotentialResponse.minimum by conjugate gradients: the same minimum, state, energy and levels, to the tolerance
    of the Newton steps.

    The unknowns are the charges p of the sites and the multipole coefficients h of order l >= 1 together, m = (p, h),
    with the multipliers lambda = (mu, gap) of the total charge and of the electrons of the conduction states. They
    are stationary where m answers its own potential, m = a(b + t - K m - E lambda), E the columns of the sites that
    lambda shifts: the maximum of the concave dual
        D(m, lambda) = -m.Km/2 - lambda.T - sum_i A_i(b_i + t_i - (Km)_i - (E lambda)_i) - sum_j B_j(t_j - (Km)_j),
    A_i the integral of the charge of a site over its level, B_j(f) = d0_j f + R_j f^2/2 that of a multipole over its
    field, T = (Q, -X - X_0). Eliminating h gives the dual of PotentialResponse.minimum. A Newton step solves
        (1 + S K) dm = r - S E dlambda, E^T (m + dm) = T,   r = a - m, S the slopes of a,
    as dm = U - V dlambda, U = r - D A^-1 D K r and V = D A^-1 D E, with A = 1 + D K D symmetric and positive, D^2 = S,
    by conjugate gradients (LowModes is their preconditioner).

    The energy is the function of m of the dense solve, with the energy of the multipoles written as
    (h - d0).f - R f^2/2 at their field f = t - K m: it is stationary in m at the minimum, so that an m with an error e
    gives the energy and its derivatives with an error e^2. The minimum is therefore held where the energy alone
    needs it, and the forces are those of the stationary energy. With training, the forces of the forces need the
    first derivatives of the minimum by the positions and the weights: a last step at A held (fixed_solve) on the
    answer with its derivatives gives them. With consumed, the levels are used beyond the stationary energy (by the
    orbital term; the ground levels of an excited state always are), which needs one order more: a second such step.
    """
    bias, dd_dE, coefficients, d0, amplitudes, band_offset, opening, splitting, background = response
    atoms, size, count = space.present, space.size, space.num_moments
    graphs = len(atoms)
    spectrum = amplitude_spectrum(amplitudes, space)
    applied = moment_projection(spectrum, space).transpose(1, 2).flatten(1)
    drive = space.multipole_drive()
    orders = torch.tensor(component_orders(space.max_l)[1:], dtype=torch.long, device=atoms.device)-1
    polar, d0 = dd_dE[..., orders].transpose(1, 2).flatten(1), d0.transpose(1, 2).flatten(1)
    origin = model.response.origin(bias, band_offset)*atoms
    formal = space.attrs@model.atomic_formal_charges
    # the atoms without a formal charge share what the formal charges of their frame leave over
    rest = atoms*(formal == 0.)
    formal = formal-rest*formal.sum(-1, keepdim=True)/rest.sum(-1, keepdim=True).clamp(min=1.)
    # the ground levels on the energy grids and the electrons of the conduction states, of the excited state
    partition = carriers = excited = held = None
    # what a carrier adds to the band opening of every excited atom, and the charges of its sites in the ground state
    growth = before = None

    def conduction(delta, states=None):
        first = slice(states)
        return model.response.conduction(
            coefficients[:, first], delta+origin[:, first], opening[:, first], partition[:, first],
            origin[:, first], None if splitting is None else splitting[:, first], reach, thermal)

    def charges_at(delta, gap=None):
        dq, states = model.response.charge(coefficients, delta[:, :size]+origin, opening, background, origin,
                                           splitting, reach, thermal)
        if gap is None:
            return formal+dq, states
        resting, resting_states, _ = conduction(delta[:, :size])
        filled, filled_states, _ = conduction(delta[:, size:]-gap[:, None], held.shape[1])
        return (torch.cat((formal+dq+resting*excited, -filled*held), 1),
                torch.cat((states-resting_states*excited, filled_states*held), 1))

    def energy_at(delta, gap=None):
        level = delta[:, :size]
        energy = formal*level+model.response.energy(coefficients, level+origin, origin, opening, background,
                                                    splitting, reach, thermal)
        if gap is None:
            return energy
        return torch.cat((energy+conduction(level)[2]*excited,
                          -conduction(delta[:, size:]-gap[:, None], held.shape[1])[2]*held), 1)

    def solve(kernel, total, shifted, level_bias, mask, targets, start, order):
        """The minimum of the sites mask at the drive total: m, lambda and the levels of the sites and fields of the
        multipoles, with the derivatives of the minimum to order. shifted are the columns E, targets T."""
        sites, gapped = mask.shape[1], shifted.shape[-1] > 1
        fixed, fixed_shifted = total.detach(), shifted.detach()
        # a frame without conduction states has no gap
        idle = torch.diag_embed((fixed_shifted.sum(1) == 0).to(total))
        preconditioner = LowModes(space, kernel, getattr(model, 'preconditioner_modes', PRECONDITIONER_MODES))
        step_tolerance, last_tolerance = getattr(model, 'solver_tolerances', (STEP_TOLERANCE, LAST_TOLERANCE))

        def levels(km, lam, total):
            field = total-km
            return (level_bias+field[:, :sites]-lam[:, :1])*mask, field[:, sites:]

        def respond(km, lam, total, at=None):
            """What the charges and multipoles answer to their levels and fields, and the slopes of the answer. With
            at = (levels, gap), the answer of the charges linearized there."""
            delta, field = levels(km, lam, total)
            gap = lam[:, 1] if gapped else None
            if at is None:
                dq, states = charges_at(delta, gap)
            else:
                dq, states = charges_at(*at)
                moved = delta-at[0]
                if gapped:
                    # the conduction states lie gap lower
                    moved = moved-(gap-at[1])[:, None]*fixed_shifted[:, :sites, 1]
                dq = dq+states*moved
            return (torch.cat((dq*mask, (d0+polar*field)*kernel.present[:, sites:]), 1),
                    torch.cat((states*mask, polar*kernel.present[:, sites:]), 1))

        def dual(m, km, lam):
            delta, field = levels(km, lam, fixed)
            return (-.5*(m*km).sum(-1)-(lam*targets).sum(-1)
                    - (energy_at(delta, lam[:, 1] if gapped else None)*mask).sum(-1)
                    - ((d0*field+.5*polar*field.square())*kernel.present[:, sites:]).sum(-1))

        def system(slopes):
            if bool((slopes < 0.).any()):
                raise ArithmeticError('A response with a negative slope: the iterative minimum needs a convex energy. '
                                      'Use newton_linear_solver direct')
            preconditioner.factor(slopes)
            root = slopes.sqrt()[..., None]
            return root, lambda v: v+root*kernel(root*v, solver=True)

        def multipliers(m, u, v, targets):
            return torch.linalg.solve(fixed_shifted.transpose(1, 2)@v+idle,
                                      (fixed_shifted*(m+u)[..., None]).sum(1)-targets)

        def step(m, residual, slopes, start):
            """Newton step dm, dlambda from m with the answer m + residual, and the solutions of its equations."""
            root, operator = system(slopes)
            right = torch.cat((root*kernel(residual[..., None], solver=True), root*fixed_shifted), -1)
            if start is not None:
                start = torch.cat((torch.zeros_like(start[..., :1]), start[..., 1:]), -1)
            solved, _ = conjugate_gradients(operator, right, preconditioner, step_tolerance, start)
            u, v = residual-(root*solved[..., :1]).squeeze(-1), root*solved[..., 1:]
            dlam = multipliers(m, u, v, targets.detach())
            return u-(v@dlam[..., None]).squeeze(-1), dlam, solved

        with torch.no_grad():
            if start is None:
                # from the responses linearized at the neutral levels
                m, lam = fixed.new_zeros(graphs, kernel.rows), fixed.new_zeros(graphs, shifted.shape[-1])
                answer, slopes = respond(torch.zeros_like(m), lam, fixed, (torch.zeros_like(mask), None))
                m, lam, solved = step(m, answer, slopes, None)
            else:
                m, lam, solved = *start, None
            km = kernel(m[..., None]).squeeze(-1)
            value = dual(m, km, lam)
            for steps in range(1, model.newton_steps+1):
                answer, slopes = respond(km, lam, fixed)
                dm, dlam, solved = step(m, answer-m, slopes, solved)
                kdm = kernel(dm[..., None]).squeeze(-1)
                slope = ((answer-m)*kdm).sum(-1)+(((fixed_shifted*answer[..., None]).sum(1)-targets)*dlam).sum(-1)
                t = torch.ones_like(slope)
                for _ in range(40):
                    trial = dual(m+t[:, None]*dm, km+t[:, None]*kdm, lam+t[:, None]*dlam)
                    accept = (trial >= value+1.e-4*t*slope) | (slope <= 1.e-12*(1.+value.abs()))
                    if bool(accept.all()):
                        break
                    t = torch.where(accept, t, .5*t)
                m, km, lam = m+t[:, None]*dm, km+t[:, None]*kdm, lam+t[:, None]*dlam
                change = float((t[:, None]*(kdm+(fixed_shifted@dlam[..., None]).squeeze(-1))).abs().max())
                if gapped:
                    change = max(change, float((t*dlam[:, 1]).abs().max()))
                value = trial if bool(accept.all()) else dual(m, km, lam)
                if change < model.newton_tolerance:
                    break
            if change > 1.e3*model.newton_tolerance:
                logging.warning(f'Newton solve of the levels stopped after {steps} steps with a level change of '
                                f'{change:.2e} V')
            # the last steps: at the slopes of the minimum, held
            _, slopes = respond(km, lam, fixed)
            root, operator = system(slopes)
            # where the derivatives of the minimum are kept, A is that of the mesh of the energy: a second solve on
            # the mesh of the linear solves, for what the first leaves on the mesh of the energy
            refine = order > 0 and space.solver_mesh is not space.mesh

            # the tolerance of the derivatives of the minimum; a held minimum needs that of a Newton step
            tolerance = last_tolerance if order else step_tolerance

            def inverse(b, start=None):
                x = conjugate_gradients(operator, b, preconditioner, tolerance, start)[0]
                if refine:
                    size = torch.linalg.vector_norm(b, dim=1)
                    for _ in range(REFINEMENTS):
                        left = b-x-root*kernel(root*x, detach=True)
                        if not bool((torch.linalg.vector_norm(left, dim=1) > tolerance*size).any()):
                            break
                        x = x+conjugate_gradients(operator, left, preconditioner, tolerance, size=size)[0]
                return x
            v = root*inverse(root*fixed_shifted, None if solved is None else solved[..., 1:])
            at = levels(km, lam, fixed)[0], lam[:, 1] if gapped else None
        if order:
            # steps at A held, on the responses linearized at the levels of the minimum (settled of the dense solve)
            # with their derivatives: each makes the derivatives of the minimum exact to one order more
            invert = fixed_solve(inverse)
            for _ in range(order):
                residual = respond(kernel(m[..., None]).squeeze(-1), lam, total, at)[0]-m
                u = residual-(root*invert(root*kernel(residual[..., None], detach=True, solver=not refine))
                              ).squeeze(-1)
                dlam = multipliers(m, u, v, targets)
                m, lam = m+u-(v@dlam[..., None]).squeeze(-1), lam+dlam
        else:
            with torch.no_grad():
                residual = respond(km, lam, fixed)[0]-m
                u = residual-(root*inverse(root*kernel(residual[..., None], solver=True))).squeeze(-1)
                dlam = multipliers(m, u, v, targets)
                m, lam = m+u-(v@dlam[..., None]).squeeze(-1), lam+dlam
            # the minimum held; it follows the total charge and the electrons of the conduction states, to first order
            moved = torch.linalg.solve(fixed_shifted.transpose(1, 2)@v+idle, (targets-targets.detach())[..., None])
            m = m+(v@moved).squeeze(-1)
        level, field = levels(kernel(m[..., None]).squeeze(-1), lam, total)
        return m, lam, level, field

    def energy_of(m, lam, level, field, level_bias, applied, sites):
        gap = lam[:, 1] if lam.shape[1] > 1 else None
        charges, moments = m[:, :sites], m[:, sites:]
        energy = ((charges*level-energy_at(level, gap)-level_bias*charges).sum(-1)
                  + ((moments-d0)*field-.5*polar*field.square()).sum(-1)-(m*applied).sum(-1))
        if growth is not None:
            moved = charges-before
            energy = energy+.25*(growth*(moved[:, :growth.shape[1]]-moved[:, size:]).square()).sum(-1)
        return energy if gap is None else energy+gap*carriers

    total, column = applied+drive, F.pad(atoms, (0, (count-1)*size))[..., None]
    excitation = wide = None
    # derivatives of the minimum that the energy needs: none where it is stationary, the first where the levels are
    # used beyond it, by the orbital term or by an excited state, and one more for the forces of the forces
    m, lam, level, field = solve(Kernel(space), total, column, bias, atoms, charge[:, None], None,
                                 int(training)+int(consumed or electrons is not None))
    sites, level_bias, shown = size, bias, applied
    if electrons is not None:
        # the conduction states are those the ground state leaves empty, on the atoms of the excited cells; the
        # excited state starts from the ground state
        partition, ground = level+origin, level
        excited = (electrons != 0.)[:, None]
        held = atoms[:, :int((atoms.sum(-1)*excited[:, 0]).max())]*excited
        states = held.shape[1]
        sites = size+states
        resting = conduction(level)[0]*atoms*excited
        carriers = electrons+resting.sum(-1)
        drive_c = space.conduction_sites(
            model.response.conduction_extent(space.attrs[:, :states], model.density_width), held,
            model.response.conduction_extent(torch.eye(space.attrs.shape[-1], dtype=atoms.dtype, device=atoms.device),
                                             model.density_width))

        def sited(values, added):
            return torch.cat((values[:, :size], added, values[:, size:]), 1)
        shown = sited(applied, conduction_projection(spectrum, space))
        total = shown+sited(drive, drive_c)
        mask, level_bias = torch.cat((atoms, held), 1), torch.cat((bias, bias[:, :states]), 1)
        rows = (count-1)*size
        columns = torch.stack((F.pad(mask, (0, rows)), F.pad(held, (size, rows))), -1)
        start = (sited(m.detach()+F.pad(resting.detach(), (0, rows)), -resting[:, :states].detach()),
                 F.pad(lam.detach(), (0, 1)))
        growth = model.response.excitation_opening(space.attrs[:, :states])
        if growth is not None:
            # the carriers of every atom, from the charges of its two sites beyond those of the ground state
            # (PotentialResponse.minimum)
            growth, before = growth*held, torch.cat((m[:, :size]+resting, -resting[:, :states]), 1)
            wider = .5*growth*(before[:, :states]-before[:, size:])
            total = total+F.pad(torch.cat((F.pad(wider, (0, size-states)), -wider), 1), (0, rows))
        m, lam, level, field = solve(Kernel(space, states, growth), total, columns, level_bias, mask,
                                     torch.stack((charge, -carriers), -1), start, int(training)+int(consumed))
        # the splitting of every atom, from its level to that of its conduction states
        excitation = ground, F.pad((level[:, :states]-level[:, size:]+lam[:, 1:])*held, (0, size-states))
        wide = m[:, size:sites]
    energy = energy_of(m, lam, level, field, level_bias, shown, sites)
    moments = m if wide is None else torch.cat((m[:, :size], m[:, sites:]), 1)
    state = torch.cat((moments.reshape(graphs, count, size).transpose(1, 2), amplitudes), -1)
    return state, energy, level[:, :size], excitation, wide
