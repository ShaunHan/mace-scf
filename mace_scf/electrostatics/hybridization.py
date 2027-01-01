"""The orbital term of PotentialResponse: the energy of the states of bonded orbitals near the Fermi level, sum_i
q(lambda_i) over the eigenvalues of their Hermitian matrices H, q = near_energy.

A frame of many atoms has it without a diagonalization (solver 'sparse'). q(x) = (sqrt(x^2 + D^2) - sqrt(x^2 + d^2))/2 is
an integral of logarithms: sqrt(x^2 + c^2) = c + (1/pi) int_c^oo rho/sqrt(rho^2 - c^2) log(1 + x^2/rho^2) drho. The sum
over the eigenvalues of H is therefore a sum over poles i rho_p on the imaginary axis (pole_expansion),

    sum_i q(lambda_i) = n (D - d)/2 + sum_p c_p (2 log|det(H - i rho_p)| - 2 n log rho_p) + t tr H^2,

to a set tolerance for every eigenvalue, about 40 poles for 1e-9 eV at d = 0.001 eV. The determinants are those of
sparse matrices: the atoms are ordered by nested dissection of their bond graph (dissection), and the matrix is
eliminated front by front (log_determinants), all poles and wave vectors at once. The cost grows with the atoms for a
chain, a ribbon or a tube, with their power 3/2 for a sheet or a slab and with their square for a solid bonded in three
dimensions, in place of their cube. Derivatives follow by automatic differentiation, of any order.
"""
import functools
import itertools
import math

import numpy as np
import torch
from ase.data import covalent_radii
from mace.modules.radial import BesselBasis, PolynomialCutoff
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from torch import nn
from torch.autograd.function import once_differentiable

# width (A) of the crystal that the Bloch phases of a periodic cell sample along each of its periodic directions
BLOCH_LENGTH = 16.
# reach of the hoppings, those between bonded atoms, in units of the sum of the covalent radii of the two atoms (at most
# r_max), and order of the polynomial that ends them there: flat along a bond
BOND_RANGE, BOND_CUTOFF = 1.6, 10
# hoppings at the start, eta hbar^2/(m r^2) (eV A^2), of ss sigma, sp sigma, pp sigma and pp pi: Harrison's for pp pi,
# half of it for the sigma bonds, whose energy stays near the bond
HOPPINGS = tuple(7.62*eta for eta in (-.3, .3, .3, -.63))
# depth (eV) from the Fermi level beyond which the backbone holds the energy of a state, and width (eV) over which the
# energy is rounded where a state crosses the Fermi level: nearly sharp as in DFT, but the gradient of a force there
# grows as one over the width
DEPTH, ROUNDING = 1., .01
# error (eV) of the pole expansion of the energy of a state
POLE_TOLERANCE = 1.e-9
# orbitals of a leaf of the dissection, and orbitals from which a set of bonded atoms is dissected at all: below, and
# where the fronts of the dissection cost more than a diagonalization, it is diagonalized
LEAF_ORBITALS, SPARSE_ORBITALS = 96, 768
# cost of a diagonalization with its derivative, per orbital cubed, in units of that of a complex multiplication of the
# elimination of a front with its derivative (measured on CPU cores)
DIAGONALIZATION_COST = .1
# most complex numbers of the fronts of the poles that are eliminated at once
FRONT_NUMBERS = 2**26


@functools.lru_cache(maxsize=64)


def near_energy(x, rounding):
    """Energy (eV) of a state at x from the Fermi level, near it: the band energy -|x|/2 of electrons that fill the
    states up to the Fermi level, less the same energy blurred over DEPTH."""
    return .5*(torch.sqrt(x**2+DEPTH**2)-torch.sqrt(x**2+rounding**2))


def divided_difference(x, c):
    """(f(a)-f(b))/(a-b) of f(x) = x/sqrt(x^2+c^2) for all pairs of x, smooth through a = b."""
    r = torch.sqrt(x**2+c**2)
    a, b, ra, rb = x[..., :, None], x[..., None, :], r[..., :, None], r[..., None, :]
    return (ra*rb+c**2-a*b)/(ra*rb*(ra+rb))


class _MomentGradient(torch.autograd.Function):
    """V g'(y) V^T of symmetric matrices with eigenvalues y >= 0 and eigenvectors V, g(x^2) = near_energy(x)."""

    @staticmethod
    def forward(ctx, moments, values, vectors, rounding):
        ctx.rounding = rounding
        ctx.save_for_backward(values, vectors)
        slope = .25*(1./torch.sqrt(values+DEPTH**2)-1./torch.sqrt(values+rounding**2))
        return (vectors*slope[..., None, :])@vectors.mT

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        values, vectors = ctx.saved_tensors
        curvature = 0.
        for c, sign in ((DEPTH, 1.), (ctx.rounding, -1.)):
            r = torch.sqrt(values+c**2)
            a, b = r[..., :, None], r[..., None, :]
            curvature = curvature-sign*.25/(a*b*(a+b))
        rotated = vectors.mT@((grad+grad.mT)/2.)@vectors
        return vectors@(curvature*rotated)@vectors.mT, None, None, None


class _MomentSum(torch.autograd.Function):
    """sum_i near_energy(sqrt(y_i)) over the eigenvalues y of symmetric matrices, the squares of energies."""

    @staticmethod
    def forward(ctx, moments, rounding):
        ctx.rounding = rounding
        values, vectors = torch.linalg.eigh(moments)
        values = values.clamp(min=0.)
        ctx.save_for_backward(moments, values, vectors)
        return near_energy(torch.sqrt(values), rounding).sum(-1)

    @staticmethod
    def backward(ctx, grad):
        return grad[..., None, None]*_MomentGradient.apply(*ctx.saved_tensors, ctx.rounding), None


class _SpectralGradient(torch.autograd.Function):
    """V q'(lambda) V^H, the derivative of sum_i q(lambda_i), q = near_energy, by the Hermitian matrix with eigenvalues
    lambda and eigenvectors V; its own derivative by the Daleckii-Krein formula, with the divided differences of q' in
    closed form, smooth through degenerate eigenvalues."""

    @staticmethod
    def forward(ctx, hamiltonian, values, vectors, rounding):
        ctx.rounding = rounding
        ctx.save_for_backward(values, vectors)
        slope = .5*values*(1./torch.sqrt(values**2+DEPTH**2)-1./torch.sqrt(values**2+rounding**2))
        return (vectors*slope[..., None, :].to(vectors.dtype))@vectors.mH

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        values, vectors = ctx.saved_tensors
        curvature = .5*(divided_difference(values, DEPTH)-divided_difference(values, ctx.rounding))
        rotated = vectors.mH@((grad+grad.mH)/2.)@vectors
        return vectors@(curvature.to(vectors.dtype)*rotated)@vectors.mH, None, None, None


class _SpectralSum(torch.autograd.Function):
    """sum_i q(lambda_i), q = near_energy, over the eigenvalues lambda of Hermitian matrices."""

    @staticmethod
    def forward(ctx, hamiltonian, rounding):
        ctx.rounding = rounding
        values, vectors = torch.linalg.eigh(hamiltonian)
        ctx.save_for_backward(hamiltonian, values, vectors)
        return near_energy(values, rounding).sum(-1)

    @staticmethod
    def backward(ctx, grad):
        hamiltonian, values, vectors = ctx.saved_tensors
        gradient = _SpectralGradient.apply(hamiltonian, values, vectors, ctx.rounding)
        return grad[..., None, None].to(gradient.dtype)*gradient, None


def pole_expansion(rounding, depth, bound, tolerance=POLE_TOLERANCE):
    """Poles rho_p and weights c_p, with the weight t of x^2, of
        q(x) = (depth - rounding)/2 + sum_p c_p log(1 + x^2/rho_p^2) + t x^2,
    q(x) = (sqrt(x^2 + depth^2) - sqrt(x^2 + rounding^2))/2, to tolerance for |x| <= bound.

    The integral over rho from rounding to depth, and that from depth to a reach beyond which log(1 + x^2/rho^2) is
    x^2/rho^2 (the term t x^2), by Gauss-Legendre rules in tau, rho = c cosh tau, which takes the root of the weight
    at rho = c. The rules grow until the sum meets q on a grid of x."""
    reach = max(4.*bound, (bound**4*depth**2/(40.*math.pi*tolerance))**.2, 2.*depth)
    x = np.concatenate(([0.], np.geomspace(1.e-3*rounding, bound, 3000), np.linspace(0., bound, 3000)))
    exact = .5*(np.sqrt(x**2+depth**2)-np.sqrt(x**2+rounding**2))-.5*(depth-rounding)
    tail = (math.asin(depth/reach)/depth-math.asin(rounding/reach)/rounding)/(2.*math.pi)

    def rule(lower, upper, count):
        nodes, weights = np.polynomial.legendre.leggauss(count)
        end = math.acosh(upper/lower)
        tau, weights = .5*end*(nodes+1.), .5*end*weights/(2.*math.pi)
        return lower*np.cosh(tau), tau, weights

    def expansion(first, second):
        rho, tau, weights = rule(rounding, depth, first)
        poles, factors = [rho], [-rounding*np.cosh(tau)*weights]
        rho, tau, weights = rule(depth, reach, second)
        poles.append(rho)
        factors.append((depth*np.cosh(tau)-rho/np.sqrt(rho**2-rounding**2)*depth*np.sinh(tau))*weights)
        return np.concatenate(poles), np.concatenate(factors)

    def error(first, second):
        rho, factors = expansion(first, second)
        return np.abs((factors*np.log1p((x[:, None]/rho)**2)).sum(1)+tail*x**2-exact).max()
    count = 4
    while error(count, count) > tolerance and count < 400:
        count += 2
    first = second = count
    while first > 2 and error(first-1, second) <= tolerance:
        first -= 1
    while second > 2 and error(first, second-1) <= tolerance:
        second -= 1
    rho, factors = expansion(first, second)
    return rho, factors, tail


def dissection(graph, weights, leaf=LEAF_ORBITALS):
    """Nested dissection of a connected graph of atoms (a symmetric sparse matrix), weights their orbitals: a tree of
    sets of atoms, each set a separator of the two subtrees below it (a level of a breadth-first search between two
    balanced halves), down to leaves of at most leaf orbitals. Returns its nodes, children before their parents, as
    (atoms, children), and the fronts of the nodes: the atoms beyond a node that are bonded to an atom of its
    subtree."""
    graph = graph.tocsr()
    nodes = []

    def build(atoms):
        heavy = weights[atoms].sum() > leaf and len(atoms) > 2
        if heavy:
            part = graph[atoms][:, atoms]
            count, labels = connected_components(part, directed=False)
            if count > 1:
                # two halves of the pieces, without a separator
                mass = np.bincount(labels, weights=weights[atoms])
                side, sums = np.zeros(count, bool), [0., 0.]
                for piece in np.argsort(-mass):
                    side[piece] = sums[1] < sums[0]
                    sums[int(side[piece])] += mass[piece]
                own, below = atoms[:0], [atoms[~side[labels]], atoms[side[labels]]]
            else:
                # levels from an end of the graph
                start = 0
                for _ in range(2):
                    level = dijkstra(part, directed=False, unweighted=True, indices=start)
                    start = int(level.argmax())
                level = level.astype(np.int64)
                mass = np.bincount(level, weights=weights[atoms])
                lower = np.cumsum(mass)-mass
                smaller = np.minimum(lower, mass.sum()-lower-mass)[1:-1]
                heavy = len(mass) > 2
                if heavy:
                    # the lightest level that leaves a quarter of the orbitals on either side, or the most balanced
                    balanced = smaller >= .25*mass.sum()
                    cut = 1+int(np.where(balanced, mass[1:-1], np.inf).argmin() if balanced.any() else smaller.argmax())
                    own, below = atoms[level == cut], [atoms[level < cut], atoms[level > cut]]
        if not heavy:
            nodes.append((atoms, []))
        else:
            children = [build(part) for part in below]
            nodes.append((own, children))
        return len(nodes)-1
    build(np.arange(graph.shape[0]))
    order = np.empty(graph.shape[0], np.int64)
    for index, (atoms, _) in enumerate(nodes):
        order[atoms] = index
    fronts = []
    for index, (atoms, children) in enumerate(nodes):
        near = graph[atoms].indices
        fronts.append(np.unique(np.concatenate([near[order[near] > index]]+[
            fronts[child][order[fronts[child]] > index] for child in children])))
    return nodes, fronts


class Elimination:
    """Fronts of the elimination of a sparse matrix of the orbitals of a set of bonded atoms, by the nested dissection
    of the atoms. rows and columns are the orbitals of the entries of the matrix, atom the atom of every orbital."""

    def __init__(self, rows, columns, atom, leaf=LEAF_ORBITALS):
        orbitals, atoms = len(atom), int(atom.max())+1
        weights = np.bincount(atom, minlength=atoms).astype(float)
        bonded = atom[rows] != atom[columns]
        graph = coo_matrix((np.ones(int(bonded.sum())), (atom[rows][bonded], atom[columns][bonded])),
                           shape=(atoms, atoms))
        nodes, fronts = dissection(graph, weights, leaf)
        first = np.cumsum(weights).astype(np.int64)-weights.astype(np.int64)

        def orbitals_of(chosen):
            return np.concatenate([np.arange(first[a], first[a]+int(weights[a])) for a in chosen]) if len(chosen) \
                else np.zeros(0, np.int64)
        # the orbitals are numbered by atom
        if not bool((np.diff(atom) >= 0).all()):
            raise ValueError('The orbitals of an elimination are ordered by their atoms')
        order = np.empty(atoms, np.int64)
        for index, (own, _) in enumerate(nodes):
            order[own] = index
        # an entry enters the front of the first of its two atoms to be eliminated
        home = np.minimum(order[atom[rows]], order[atom[columns]])
        sort = np.argsort(home, kind='stable')
        bounds = np.searchsorted(home[sort], np.arange(len(nodes)+1))
        place = np.full(orbitals, -1, np.int64)
        self.steps, self.work, self.numbers = [], 0., 0
        held = [None]*len(nodes)
        for index, (own, children) in enumerate(nodes):
            own, front = orbitals_of(own), orbitals_of(fronts[index])
            held[index] = front
            size, total = len(own), len(own)+len(front)
            place[own], place[front] = np.arange(size), size+np.arange(len(front))
            entries = sort[bounds[index]:bounds[index+1]]
            merged = [(child, place[held[child]]) for child in children if len(held[child])]
            self.steps.append((size, total, entries, place[rows[entries]]*total+place[columns[entries]], merged))
            rest = total-size
            # complex multiplications of the factorization, the solve and the product of a front
            self.work += size**3/3.+size**2*rest+size*rest**2
            self.numbers += total**2
            place[own], place[front] = -1, -1
        self.orbitals = orbitals

    def to(self, device):
        self.steps = [(size, total, torch.as_tensor(entries, device=device), torch.as_tensor(spot, device=device),
                       [(child, torch.as_tensor((where[:, None]*total+where[None, :]).ravel(), device=device))
                        for child, where in merged]) for size, total, entries, spot, merged in self.steps]
        return self

    def log_determinants(self, values, poles):
        """log|det(H - i rho)| for the matrices H of entries values (matrices, entries), real or complex, and the
        poles rho (poles,): (matrices, poles)."""
        count = len(values)
        values = values.to(torch.complex128 if values.dtype in (torch.float64, torch.complex128) else torch.complex64)
        shift = torch.complex(torch.zeros_like(poles), poles).to(values.dtype)
        result = poles.new_zeros(count, len(poles))
        updates = {}
        for index, (size, total, entries, spot, merged) in enumerate(self.steps):
            front = values.new_zeros(count, total*total).index_add(1, spot, values[:, entries])
            front = front[:, None].expand(-1, len(poles), -1)
            for child, where in merged:
                front = front.index_add(2, where, updates.pop(child).flatten(2))
            front = front.reshape(count, len(poles), total, total)
            if not size:
                updates[index] = front
                continue
            corner = front[..., :size, :size]-shift[:, None, None]*torch.eye(size, dtype=values.dtype,
                                                                             device=values.device)
            factors, pivots = torch.linalg.lu_factor(corner)
            result = result+factors.diagonal(dim1=-2, dim2=-1).abs().log().sum(-1)
            if total > size:
                updates[index] = front[..., size:, size:]-front[..., size:, :size]@torch.linalg.lu_solve(
                    factors, pivots, front[..., :size, size:])
        return result


def pole_sum(elimination, values, squares, expansion, depth, rounding, create_graph, numbers=FRONT_NUMBERS):
    """sum_i q(lambda_i) of the matrices of entries values (matrices, entries), squares their tr H^2, by the poles and
    weights expansion (pole_expansion). Without create_graph, the poles are eliminated a few at a time and the graph
    of each elimination is freed for its derivative by the entries, which the result then carries to first order: the
    forces of a frame of many atoms; with it, the graph of every pole is kept, for the forces of the forces."""
    rho, factors, tail = expansion
    rho, factors = (torch.as_tensor(v, dtype=squares.dtype, device=values.device) for v in (rho, factors))
    orbitals = elimination.orbitals
    constant = .5*orbitals*(depth-rounding)-2.*orbitals*(factors*rho.log()).sum()
    step = max(1, int(numbers)//max(1, len(values)*elimination.numbers))
    if create_graph or not values.requires_grad:
        total = sum((2.*factors[i:i+step]*elimination.log_determinants(values, rho[i:i+step])).sum(-1)
                    for i in range(0, len(rho), step))
        return constant+total+tail*squares
    held = values.detach().requires_grad_(True)
    total, slope = 0., torch.zeros_like(held)
    for i in range(0, len(rho), step):
        part = (2.*factors[i:i+step]*elimination.log_determinants(held, rho[i:i+step])).sum(-1)
        slope = slope+torch.autograd.grad(part.sum(), held)[0]
        total = total+part.detach()
    moved = values-values.detach()
    moved = (slope.conj()*moved).real if moved.is_complex() else slope*moved
    return constant+total+moved.sum(-1)+tail*squares


def bloch_grid(cell, crossed, length):
    """Bloch wave vectors k = sum_j (p_j/n_j) b_j of every frame, b_j the reciprocal vectors of its cell: along a
    direction that bonds cross (frames, 3) n_j = ceil(length/d_j), d_j the spacing of its lattice planes, so that the
    phases sample a crystal at least length wide; along the others no bond carries a phase, so n_j = 1: the Gamma point
    alone for a molecule, a cluster or the vacuum of a slab, in a periodic box or not (and for every frame at length
    0). The hoppings are real, so -k gives the energy of k: each pair is taken once, with twice the weight. Returns the
    frame, the steps p and counts n (wave vectors, 3), the weight (1/prod(n) or 2/prod(n)) of every wave vector, and
    whether its phases are real (every 2 p_j/n_j an integer: the Gamma point and the zone boundary)."""
    cells, periodic = cell.detach().double().cpu(), crossed.cpu()
    frames, steps, counts, weights = [], [], [], []
    for frame in range(len(cells)):
        a = cells[frame]
        volume = float(torch.linalg.det(a).abs())
        n = [1, 1, 1]
        for j in range(3):
            if bool(periodic[frame, j]) and volume > 0.:
                area = float(torch.linalg.vector_norm(torch.linalg.cross(a[(j+1) % 3], a[(j+2) % 3])))
                # a width that divides the length counts as dividing it
                n[j] = max(1, math.ceil(length*area/volume-1.e-9))
        index = {}
        for p in itertools.product(*(range(c) for c in n)):
            partner = tuple(-q % c for q, c in zip(p, n))
            if partner in index:
                weights[index[partner]] += 1./math.prod(n)
                continue
            index[p] = len(frames)
            frames.append(frame)
            steps.append(p)
            counts.append(n)
            weights.append(1./math.prod(n))
    steps, counts = torch.tensor(steps, device=cell.device), torch.tensor(counts, device=cell.device)
    return (torch.tensor(frames, device=cell.device), steps, counts,
            torch.tensor(weights, dtype=cell.dtype, device=cell.device), ((2*steps) % counts == 0).all(-1))


def bloch_phase(values, turns, count, real):
    """values times exp(2 pi i turns/count), exact where these phases are real, +1 or -1."""
    if real:
        return values*(1-2*(2*turns//count)).to(values.dtype)
    angle = 2.*math.pi*turns.to(values.dtype)/count.to(values.dtype)
    return values*torch.polar(torch.ones_like(angle), angle)


def members(sizes):
    """The group of every member of groups of these sizes, one group after the other, and its place in its group."""
    group = torch.repeat_interleave(torch.arange(len(sizes), device=sizes.device), sizes)
    return group, torch.arange(len(group), device=sizes.device)-(torch.cumsum(sizes, 0)-sizes)[group]


class Hybridization(nn.Module):
    """Energy that the orbitals of the atoms gain when bonded atoms share their electrons, near the Fermi level.

    Every atom has an s orbital and, from lithium on, three p orbitals (s alone for a response of charges alone), each
    one state per spin, as full as the atom fills the band states of both spins (not its background), so that both spins
    hybridize alike: the state lies where a Fermi function as wide as the states of the density of states fills it as
    far, at the Fermi level for a half-filled atom, far below it for a filled one and far above it for an empty one,
    shifted for each shell by a readout of the features of the response. The orbitals of bonded atoms (BOND_RANGE)
    couple by Slater-Koster hoppings, ss sigma, sp sigma, pp sigma and pp pi: they start at the universal 1/r^2 law
    (HOPPINGS), take a learned radial function on top and scale with the amplitude of the orbital of either atom.

    The energy is that of the states of the coupled orbitals, near_energy of the eigenvalues of their Hamiltonian H,
    less its second-moment approximation (Friedel): near_energy of the square roots of the eigenvalues of the block of
    H^2 of every atom, which holds its levels and the hoppings of its own bonds. An atom alone and a single bond between
    two equal atoms have none of it. What is left comes from paths over several bonds, which carry the energy of a bond
    far along a conjugated chain or through a metal; the energy of an atom's own bonds, and that of the states beyond
    DEPTH, stay near the atom, where the backbone sees them, and are left out.

    A periodic cell stands for its infinite crystal: a bond to an image in the cell m carries the Bloch phase exp(2 pi i
    k.m), and the energy is the mean over the wave vectors k of bloch_grid, which samples a crystal at least
    bloch_length wide, so that a path that winds around the cell is not taken for one that closes in the crystal. The
    energy enters with a learned strength that starts at zero: a model starts from its backbone, a finetune from its
    foundation model.
    """

    def __init__(self, r_max, atomic_numbers, width, max_l=1, num_basis=8, bloch_length=BLOCH_LENGTH):
        super().__init__()
        self.shells = 2 if max_l >= 1 else 1
        self.r_max = float(r_max)
        self.bloch_length = float(bloch_length)
        self.rounding = ROUNDING
        self.bessel = BesselBasis(BOND_RANGE, num_basis)
        self.cutoff = PolynomialCutoff(BOND_RANGE, BOND_CUTOFF)
        self.hopping = nn.Linear(num_basis, 4 if self.shells == 2 else 1, bias=False)
        self.species_amplitude = nn.Parameter(torch.ones(len(atomic_numbers), self.shells))
        self.amplitude_readout = nn.Linear(width, self.shells)
        self.level_readout = nn.Linear(width, self.shells)
        self.strength = nn.Parameter(torch.zeros(()))
        for readout in (self.hopping, self.amplitude_readout, self.level_readout):
            nn.init.zeros_(readout.weight)
            if readout.bias is not None:
                nn.init.zeros_(readout.bias)
        self.register_buffer('radius', torch.tensor(covalent_radii[list(atomic_numbers)],
                                                    dtype=torch.get_default_dtype()))
        self.register_buffer('occupied', torch.tensor([[True]+[z > 2]*3*(self.shells-1) for z in atomic_numbers]))

    def __setstate__(self, state):
        # models saved before they had a rounding of their own are ten times sharper outside of their training
        super().__setstate__({'rounding': .1*ROUNDING, **state})

    def blocks(self, amplitude, vectors, lengths, bonds):
        """Hoppings (eV) of every bond between the orbitals of its two atoms, bonds the lengths in units of the
        sum of the covalent radii."""
        first, second = amplitude
        start = lengths.new_tensor(HOPPINGS[:self.hopping.out_features])
        t = (start/lengths**2+self.hopping(self.bessel(bonds)))*self.cutoff(bonds)
        ss = t[:, 0]*first[:, 0]*second[:, 0]
        if self.shells == 1:
            return ss[:, None, None]
        u = vectors/lengths
        sp, ps = t[:, 1]*first[:, 0]*second[:, 1], -t[:, 1]*first[:, 1]*second[:, 0]
        sigma, pi = t[:, 2]*first[:, 1]*second[:, 1], t[:, 3]*first[:, 1]*second[:, 1]
        pp = (pi[:, None, None]*torch.eye(3, dtype=u.dtype, device=u.device)
              + (sigma-pi)[:, None, None]*u[:, :, None]*u[:, None, :])
        return torch.cat((torch.cat((ss[:, None, None], sp[:, None, None]*u[:, None, :]), -1),
                          torch.cat((ps[:, None, None]*u[:, :, None], pp), -1)), 1)

    def spectral_sums(self, energy, level, atom, block, occupied, space, edge_index, unit_shifts, grid, rounding,
                      training, solver):
        """energy (frames,) plus sum_k w_k sum_i near_energy(lambda_ik) of every frame, over its wave vectors k (grid) and
        the eigenvalues of the matrices of its orbitals at them: the levels level of the orbitals of the atoms atom, and
        the Bloch sums of the hoppings block, real at the Gamma point and the zone boundary and complex elsewhere.

        With solver 'dense' a frame has one matrix of all its orbitals. With 'sparse' it has one for every set of atoms
        that bonds join, since the hoppings are those of bonds: the molecules of a liquid, a slab with what is bound to
        it. The matrices of one size are diagonalized at once, but a set of many orbitals is summed over poles
        (pole_sum) where the fronts of its dissection cost less than its diagonalization: a chain, a sheet, a slab or a
        solid of many atoms."""
        sender, receiver = edge_index
        device, count, labels = block.device, len(space.counts), space.batch
        if solver == 'sparse':
            graph = coo_matrix((np.ones(len(sender)), (sender.cpu().numpy(), receiver.cpu().numpy())),
                               shape=(len(occupied),)*2)
            count, labels = connected_components(graph, directed=False)
            labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        # the set of every orbital and its place among the orbitals of its set, which are ordered by their atoms
        own = labels[atom]
        sizes = torch.bincount(own, minlength=count)
        ordering = torch.argsort(own, stable=True)
        place = torch.empty_like(ordering)
        place[ordering] = members(sizes)[1]
        number = (torch.cumsum(occupied.flatten(), 0)-1).view_as(occupied)
        # the entries of the matrices: the hoppings, then the levels
        bond, a, b = (occupied[sender][:, :, None] & occupied[receiver][:, None, :]).nonzero().unbind(-1)
        rows = torch.cat((place[number[sender[bond], a]], place))
        columns = torch.cat((place[number[receiver[bond], b]], place))
        values = torch.cat((block[bond, a, b], level))
        group = torch.cat((labels[sender[bond]], own))
        shifts = torch.cat((unit_shifts.round().long()[bond], unit_shifts.new_zeros(len(level), 3, dtype=torch.long)))
        home = torch.zeros(count, dtype=torch.long, device=device).index_put((labels,), space.batch)
        # every set with every wave vector of its frame
        frames, steps, counts, weights, real = grid
        per_frame = torch.bincount(frames, minlength=len(space.counts))
        waves = per_frame[home]
        first = torch.cumsum(waves, 0)-waves
        each, nth = members(waves)
        vector = (torch.cumsum(per_frame, 0)-per_frame)[home][each]+nth
        # every entry with every wave vector of its set, and the turns of its phase exp(2 pi i k.m), m the cell that a
        # hopping leads to, in units of 1/prod(n)
        hop, nth = members(waves[group])
        matrix = first[group[hop]]+nth
        wave = vector[matrix]
        total = counts.prod(-1)[wave]
        turns = (steps[wave]*shifts[hop]*(total[:, None]//counts[wave])).sum(-1) % total
        # the sets of many orbitals whose dissection costs less than their diagonalization: summed over poles
        dissected = torch.zeros(count, dtype=torch.bool, device=device)
        tolerance = getattr(self, 'pole_tolerance', POLE_TOLERANCE)
        large = (sizes >= getattr(self, 'sparse_orbitals', SPARSE_ORBITALS)) & (solver == 'sparse')
        for chosen in torch.nonzero(large).flatten().tolist():
            mine = group == chosen
            atoms = torch.unique_consecutive(atom[own == chosen], return_inverse=True)[1]
            elimination = Elimination(rows[mine].cpu().numpy(), columns[mine].cpu().numpy(), atoms.cpu().numpy())
            pick, which = group[hop] == chosen, vector[first[chosen]:first[chosen]+waves[chosen]]
            entries, plain = values[mine], bool(real[which].all())
            entries = bloch_phase(entries, *(x[pick].view(len(entries), -1).T for x in (turns, total)), plain)
            # every eigenvalue lies within the largest sum of a row
            bound = float(values.new_zeros(entries.shape[0], int(sizes[chosen])).index_add(
                1, rows[mine], entries.detach().abs()).max())
            expansion = pole_expansion(rounding, DEPTH, 2.**math.ceil(math.log2(max(bound, DEPTH))), tolerance)
            cost = DIAGONALIZATION_COST*(1. if plain else 4.)*float(sizes[chosen])**3
            # a training step keeps the fronts of every pole for the forces of the forces
            kept = training and len(expansion[0])*len(entries)*elimination.numbers > FRONT_NUMBERS
            if kept or len(expansion[0])*elimination.work >= cost:
                continue
            dissected[chosen] = True
            sums = pole_sum(elimination.to(device), entries, entries.abs().square().sum(-1), expansion, DEPTH, rounding,
                            training)
            energy = energy.index_add(0, frames[which], weights[which]*sums)
        # the others: the matrices of one size are diagonalized at once
        kinds, orbitals, dense = real[vector], sizes[each], ~dissected[each]
        for kind, size in sorted({(bool(r), int(s)) for r, s in zip(kinds[dense].tolist(), orbitals[dense].tolist())},
                                 reverse=True):
            chosen = (kinds == kind) & (orbitals == size) & dense
            which, pick = torch.nonzero(chosen).squeeze(-1), chosen[matrix]
            position = torch.zeros_like(each)
            position[which] = torch.arange(len(which), device=device)
            value = bloch_phase(values[hop[pick]], turns[pick], total[pick], kind)
            entry = (position[matrix[pick]]*size+rows[hop[pick]])*size+columns[hop[pick]]
            states = value.new_zeros(len(which)*size*size).index_add(0, entry, value).view(len(which), size, size)
            energy = energy.index_add(0, frames[vector[which]],
                                      weights[vector[which]]*_SpectralSum.apply(states, rounding))
        return energy

    def forward(self, chemical, attrs, space, edge_index, vectors, lengths, unit_shifts, band, places, width,
                training=False, solver='dense'):
        """band (frames, atoms, states) are the electrons of the band states of every atom, places their depths below
        the Fermi level (eV), each state a Gaussian step of half width width; unit_shifts are the cells of the
        receivers of the edges; training marks a training step. solver is 'dense', one diagonalization of all orbitals
        of a frame for each wave vector, or 'sparse', the same sum from the sets of bonded atoms (spectral_sums)."""
        if solver not in ('dense', 'sparse'):
            raise ValueError(f'The solver of the orbital term is dense or sparse, not {solver}')
        rounding = ROUNDING if training else self.rounding
        species = space.unpack(attrs)
        occupied = self.occupied[species.argmax(-1)]
        bonds = lengths/(species@self.radius)[edge_index].sum(0).clamp(max=self.r_max/BOND_RANGE)[:, None]
        near = bonds[:, 0] < BOND_RANGE
        edge_index, vectors, lengths, unit_shifts = edge_index[:, near], vectors[near], lengths[near], unit_shifts[near]
        amplitude = species@self.species_amplitude+space.unpack(self.amplitude_readout(chemical))
        block = self.blocks(amplitude[edge_index], vectors, lengths, bonds[near])
        # the level a Fermi function as wide as the states fills as far as the atom fills its band states of both
        # spins: both spins hybridize alike, and the spin splitting stays with the band states
        weight = torch.log(torch.where(band > 0., band, 1.))
        filling = width*(torch.logsumexp(weight+torch.special.log_ndtr(-2.**.5*places/width), -1)
                         - torch.logsumexp(weight+torch.special.log_ndtr(2.**.5*places/width), -1))
        atom, orbital = occupied.nonzero().unbind(-1)
        level = space.unpack(filling[..., None]+self.level_readout(chemical))[atom, orbital.clamp(max=1)]
        frames = len(space.counts)
        crossed = lengths.new_zeros(frames, 3).index_add(
            0, space.batch[edge_index[0]], (unit_shifts != 0).to(lengths.dtype)) > 0
        grid = bloch_grid(space.cell, crossed, self.bloch_length)
        # the block of H^2 of every atom, its levels and the hoppings of its bonds; an orbital that it lacks is a zero
        sender, receiver = edge_index
        block = block*(occupied[sender][:, :, None] & occupied[receiver][:, None, :])
        moments = torch.diag_embed(level.new_zeros(occupied.shape).index_put((atom, orbital), level**2)).index_add(
            0, sender, block@block.mT)
        local = _MomentSum.apply(moments, rounding)-near_energy(level.new_zeros(()), rounding)*(~occupied).sum(-1)
        energy = lengths.new_zeros(frames).index_add(0, space.batch, local, alpha=-1.)
        energy = self.spectral_sums(energy, level, atom, block, occupied, space, edge_index, unit_shifts, grid, rounding,
                                    training, solver)
        # both spins
        return 2.*self.strength*energy
