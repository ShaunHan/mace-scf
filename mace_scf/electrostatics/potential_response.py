import logging

import ase.io
import numpy as np
import torch
from e3nn import o3
from graph_longrange.gto_utils import gto_basis_kspace_cutoff
from graph_longrange.utils import FIELD_CONSTANT
from mace.modules import ScaleShiftMACE
from mace.modules.utils import prepare_graph
from mace.tools.scatter import scatter_sum
from torch import nn

from .atomic_response import (ENERGY_RANGE, INSULATING_LEVEL_RANGE, RESOLUTION, AtomicResponse,
                              gaussian_step)
from .fourier_space import (FORM_FACTOR_GRID, FourierSpace, amplitude_spectrum, coefficient_contributions,
                            component_orders, moment_projection, point_modes, upstream_basis)

# most electrons (e) between a band edge and the Fermi level of a cell, half a state
BAND_EDGE_ELECTRONS = 1.
# band edge count per volume (e/A^3) of a model whose training data have no density of states label
BAND_EDGE_DENSITY = 7.5e-5


def screen_moments(kernel, total, response, d0, size):
    """Eliminates the moments of order l >= 1, linear in their fields: the screened kernel and drive of the charges.

    The moments are h = d0 + R (t - K_hq q - K_hh h). With h = d0 + D y, D = R^1/2, y solves
    (1 + D K_hh D) y = D (t - K_hh d0 - K_hq q).
    """
    k_qq, t_q = kernel[:, :size, :size], total[:, :size]
    if kernel.shape[-1] == size:
        return k_qq, t_q, None
    k_qh, k_hq, k_hh = kernel[:, :size, size:], kernel[:, size:, :size], kernel[:, size:, size:]
    present = response > 0
    root = torch.where(present, response, 1.).sqrt()*present
    system = root[..., None]*k_hh*root[:, None, :]+torch.eye(k_hh.shape[-1], dtype=kernel.dtype, device=kernel.device)
    coupling = root[..., None]*k_hq
    drive = root*(total[:, size:]-(k_hh@d0[..., None]).squeeze(-1))
    # LU solve, which stays on cuSOLVER and cuBLAS for every batch
    solved = torch.linalg.solve(system, torch.cat((coupling, drive[..., None]), -1))
    y, z = solved[..., :size], solved[..., size]
    t_q = t_q-(k_qh@d0[..., None]).squeeze(-1)-(coupling.transpose(1, 2)@z[..., None]).squeeze(-1)
    return k_qq-coupling.transpose(1, 2)@y, t_q, (root, y, z)


def screened_moments(charges, d0, screening):
    root, y, z = screening
    return d0+root*(z-(y@charges[..., None]).squeeze(-1))


def solve_charges(effective, drive, fixed, slope, bias, target, mask):
    """Charges of the responses linearized as fixed + slope (bias + phi - mu), at total charge target."""
    operator = torch.eye(mask.shape[-1], dtype=effective.dtype, device=effective.device)+slope[..., None]*effective
    solved = torch.linalg.solve(operator, torch.stack((fixed+slope*(bias+drive), slope), -1))
    mu = ((solved[..., 0]*mask).sum(-1)-target)/(solved[..., 1]*mask).sum(-1)
    return (solved[..., 0]-mu[:, None]*solved[..., 1])*mask, mu


def reserve_solvers(device):
    """Creates the cuSOLVER and cuBLAS handles of this thread and of the autograd thread while the GPU is empty."""
    if torch.device(device).type != 'cuda':
        return
    torch.backends.cuda.preferred_linalg_library('cusolver')
    matrix = torch.eye(512, dtype=torch.float64, device=device, requires_grad=True)
    torch.linalg.solve(matrix@matrix, torch.ones(512, 1, dtype=torch.float64, device=device)).sum().backward()


class PotentialResponse(ScaleShiftMACE):
    """MACE whose atoms carry a local density of states and multipole response, at the minimum of the energy for a
    given total charge, counter charge and field."""

    newton_steps, newton_tolerance = 200, 1.e-6

    def __init__(self, density_width=1.5, kspace_cutoff_factor=1., fermi_level_offset=0.,
                 short_range_potential=True, energy_range=ENERGY_RANGE, smearing_width=RESOLUTION,
                 band_edge_density=None, max_l=1, completion_max_l=None, spin_polarized=False, vector_layers=None,
                 **kwargs):
        super().__init__(keep_last_layer_irreps=True, **kwargs)
        # the energy zeros of the elements train with the model
        self.atomic_energies_fn.atomic_energies = nn.Parameter(self.atomic_energies_fn.atomic_energies.clone())
        irreps = o3.Irreps(str(self.products[0].linear.irreps_out))
        if {ir for _, ir in irreps} != {o3.Irrep('0e'), o3.Irrep('1o')}:
            raise ValueError('PotentialResponse needs scalar and vector features, e.g. hidden_irreps 64x0e + 64x1o')
        self.read_layers()
        self.layout = 'mul_ir'
        self.density_width = float(density_width)
        self.max_l = int(max_l)
        self.completion_max_l = self.max_l if completion_max_l is None else int(completion_max_l)
        # the local amplitudes, Gaussian potentials of the density width and twice it on every atom
        sources = [self.density_width, 2*self.density_width] if short_range_potential else []
        self.register_buffer('source_widths', torch.tensor(sources))
        self.register_buffer('kspace_cutoff', torch.tensor(kspace_cutoff_factor*gto_basis_kspace_cutoff(
            [self.density_width], max(self.max_l, self.completion_max_l, 1))))
        self.register_buffer('fermi_level_offset', torch.tensor(float(fermi_level_offset)))
        num_elements = len(self.atomic_numbers)
        # potential integrals and form factors of the neutral atoms (initialize_potential_response)
        self.register_buffer('vacuum_reference_integrals', torch.zeros(num_elements))
        self.register_buffer('neutral_atom_form_factors', torch.zeros(num_elements, len(FORM_FACTOR_GRID)))
        # a counter charge overlaps the neutral atoms, except in constant potential MD
        self.counter_charge_overlap = True
        # band edge count per volume (e/A^3), fitted to the density of states labels when not given
        self.band_edge_density = None if band_edge_density is None else float(band_edge_density)
        self.response = AtomicResponse(irreps.count('0e'), irreps.count('1o'), int(self.num_interactions),
                                       num_elements, len(sources), energy_range=energy_range,
                                       smearing_width=float(smearing_width), max_l=self.max_l,
                                       completion_max_l=self.completion_max_l, spin_polarized=spin_polarized,
                                       vector_layers=vector_layers)

    def __getstate__(self):
        # the replay head of a multihead finetuning is not saved
        state = self.__dict__.copy()
        state.pop('replay', None)
        state['_modules'] = type(state['_modules'])((k, v) for k, v in state['_modules'].items() if k != 'replay_head')
        return state

    def read_layers(self):
        """Where the scalars and the vectors of every layer lie in its features."""
        self.feature_slices = []
        for product in self.products:
            irreps = o3.Irreps(str(product.linear.irreps_out))
            self.feature_slices.append([(sl.start, sl.stop, mul, ir.l) for (mul, ir), sl in
                                        zip(irreps, irreps.slices()) if ir in (o3.Irrep('0e'), o3.Irrep('1o'))])

    def node_features(self, node_feats, slices):
        scalars, vectors = [], [node_feats.new_zeros(len(node_feats), 0, 3)]
        for start, stop, mul, l in slices:
            block = node_feats[:, start:stop]
            if l == 0:
                scalars.append(block)
            elif self.layout == 'ir_mul':
                vectors.append(block.reshape(-1, 3, mul).transpose(-1, -2))
            else:
                vectors.append(block.reshape(-1, mul, 3))
        return torch.cat(scalars, -1), torch.cat(vectors, -2)

    def backbone(self, data, ctx):
        """Local energies and the scalar and vector features of all layers."""
        node_attrs = data['node_attrs']
        if hasattr(self, 'foundation_element_map'):
            node_attrs = node_attrs@self.foundation_element_map
            numbers = self.foundation_atomic_numbers
        else:
            numbers = self.atomic_numbers
        num_atoms_arange = torch.arange(len(node_attrs), device=node_attrs.device)
        node_heads = torch.zeros_like(num_atoms_arange)
        node_feats = self.node_embedding(node_attrs)
        edge_attrs = self.spherical_harmonics(ctx.vectors)
        edge_feats, cutoff = self.radial_embedding(ctx.lengths, node_attrs, data['edge_index'], numbers)
        node_feats_list = []
        for i, (interaction, product) in enumerate(zip(self.interactions, self.products)):
            node_feats, sc = interaction(node_attrs=node_attrs, node_feats=node_feats, edge_attrs=edge_attrs,
                                         edge_feats=edge_feats, edge_index=data['edge_index'], cutoff=cutoff,
                                         first_layer=(i == 0))
            node_feats_list.append(product(node_feats=node_feats, sc=sc, node_attrs=node_attrs))
            node_feats = node_feats_list[-1]
        energies = [readout(node_feats_list[-1 if len(self.readouts) == 1 else i], node_heads)[num_atoms_arange, node_heads]
                    for i, readout in enumerate(self.readouts)]
        node_energy = self.scale_shift(torch.stack(energies).sum(0), node_heads)
        node_energy = node_energy+self.atomic_energies_fn(data['node_attrs'])[num_atoms_arange, node_heads]
        if getattr(self, 'pair_repulsion', False):
            node_energy = node_energy+self.pair_repulsion_fn(ctx.lengths, node_attrs, data['edge_index'], numbers)
        scalars, vectors = zip(*[self.node_features(feats, slices)
                                 for feats, slices in zip(node_feats_list, self.feature_slices)])
        return node_energy, torch.cat(scalars, -1), torch.cat(vectors, -2)

    def minimum(self, response, space, charge, rest=None):
        """Minimum of the energy of the responses at total charge charge, by damped Newton steps on its concave dual
        D(p, mu) = -p.Kp/2 - mu Q - sum_i A_i(b_i + v_i - (Kp)_i - mu). Returns the state, the energy of the response
        and the levels of the atoms.

        With rest, the levels of the atoms in the neutral cell, the band states of an atom further than
        INSULATING_LEVEL_RANGE from its neutral level keep their electrons of the neutral cell: the bands of an
        insulating atom stay closed, the states at the neutral level of a metallic atom answer as trained
        (insulating atom charge constraint).
        """
        bias, dd_dE, coefficients, d0, amplitudes, band_offset, opening, splitting, background = response
        mask, size, count = space.present, space.size, space.num_moments
        kernel, drive = space.multipole_terms()
        applied = moment_projection(amplitude_spectrum(amplitudes, space), space).transpose(1, 2).flatten(1)
        orders = torch.tensor(component_orders(space.max_l)[1:], dtype=torch.long, device=mask.device)-1
        dd_dE, d0 = dd_dE[..., orders].transpose(1, 2).flatten(1), d0.transpose(1, 2).flatten(1)
        effective, drive_q, screening = screen_moments(kernel, applied+drive, dd_dE, d0, size)
        drive_q = drive_q*mask
        base = (bias+drive_q)*mask
        origin = self.response.origin(bias, band_offset)*mask
        empty = torch.zeros_like(background)

        def bands(delta, reach=None):
            """Charge, density of states and energy of the band states of every atom at the level delta from its
            neutral level; with reach, of the states within reach of the neutral level."""
            reached = delta if reach is None else delta.clamp(-reach, reach)
            dq, n = self.response.charge(coefficients, reached+origin, opening, empty, origin=origin,
                                         splitting=splitting)
            integral = self.response.energy(coefficients, reached+origin, origin, opening, empty, splitting)
            return dq, n*(reached == delta), integral+dq*(delta-reached)

        if rest is not None:
            # what the band states beyond the range hold in the neutral cell
            (all_dq, _, all_integral), (dq, _, integral) = bands(rest), bands(rest, INSULATING_LEVEL_RANGE)
            kept = all_dq-dq
            kept_integral = all_integral-integral-kept*rest

        def charges_at(delta):
            """Charge and density of states of every atom at the level delta from its neutral level."""
            if rest is None:
                return self.response.charge(coefficients, delta+origin, opening, background, origin=origin,
                                            splitting=splitting)
            dq, n, _ = bands(delta, INSULATING_LEVEL_RANGE)
            return dq+kept+background*delta, n+background

        def energy_at(delta):
            """Integral of the charge of every atom over its level, from its neutral level to delta."""
            if rest is None:
                return self.response.energy(coefficients, delta+origin, origin, opening, background, splitting)
            return (bands(delta, INSULATING_LEVEL_RANGE)[2]+kept*delta+kept_integral
                    + .5*background*delta.square())

        def dual(p, mu, kp):
            delta = (base-kp-mu[:, None])*mask
            return -.5*(p*kp).sum(-1)-mu*charge-(energy_at(delta)*mask).sum(-1)

        def linearized(delta):
            dq, n = charges_at(delta)
            return *solve_charges(effective, drive_q, (dq-n*delta)*mask, n*mask, bias, charge, mask), dq*mask
        with torch.no_grad():
            p, mu, _ = linearized(torch.zeros_like(mask))
            kp = (effective@p[..., None]).squeeze(-1)
            value = dual(p, mu, kp)
            for steps in range(1, self.newton_steps+1):
                target, target_mu, dq = linearized((base-kp-mu[:, None])*mask)
                dp, dmu = target-p, target_mu-mu
                kdp = (effective@dp[..., None]).squeeze(-1)
                slope = ((dq-p)*kdp).sum(-1)+(dq.sum(-1)-charge)*dmu
                t = torch.ones_like(mu)
                for _ in range(40):
                    trial = dual(p+t[:, None]*dp, mu+t*dmu, kp+t[:, None]*kdp)
                    accept = (trial >= value+1.e-4*t*slope) | (slope <= 1.e-12*(1.+value.abs()))
                    if bool(accept.all()):
                        break
                    t = torch.where(accept, t, .5*t)
                p, mu, kp = p+t[:, None]*dp, mu+t*dmu, kp+t[:, None]*kdp
                value = trial if bool(accept.all()) else dual(p, mu, kp)
                change = float((t[:, None]*(kdp+dmu[:, None])*mask).abs().max())
                if change < self.newton_tolerance:
                    break
        if change > 1.e3*self.newton_tolerance:
            logging.warning(f'Newton solve of the levels stopped after {steps} steps with a level change of '
                            f'{change:.2e} V')
        delta = (base-kp-mu[:, None])*mask
        # values of the solve, derivatives of the responses linearized at its levels
        linear, linear_mu, _ = linearized(delta.detach())
        charges, mu = p+(linear-linear.detach()), mu+(linear_mu-linear_mu.detach())
        level = (bias+drive_q-(effective@charges[..., None]).squeeze(-1)-mu[:, None])*mask
        moments = charges if screening is None else torch.cat((charges, screened_moments(charges, d0, screening)), -1)
        field = applied+drive-(kernel@moments[..., None]).squeeze(-1)
        energy = ((charges*level-energy_at(level)-bias*charges).sum(-1)
                  + .5*((moments[:, size:]-d0)*field[:, size:]).sum(-1)-(moments*applied).sum(-1))
        state = torch.cat((moments.reshape(len(mask), count, size).transpose(1, 2), amplitudes), -1)
        return state, energy, level

    def forward(self, data, training=False, compute_force=True, compute_virials=False, compute_stress=False,
                band_edges=False, dos=False, insulating_atom_charge_constraint=False, **kwargs):
        if compute_virials or compute_stress:
            raise NotImplementedError('PotentialResponse computes no stress')
        if data['positions'].is_cuda and torch.backends.cuda.preferred_linalg_library().name != 'Cusolver':
            torch.backends.cuda.preferred_linalg_library('cusolver')
        with torch.enable_grad():
            data = dict(data)
            charge = data['total_charge'].reshape(-1).clone().requires_grad_(True)
            counter = data['counter_charge'].reshape(-1).clone().requires_grad_(True)
            data['counter_charge'] = counter
            ctx = prepare_graph(data)
            positions = ctx.positions
            node_energy, scalars, vectors = self.backbone(data, ctx)
            space = FourierSpace(self, data, positions)
            response = self.response(*self.response.features(space.pack(scalars), space.pack(vectors)), space.attrs,
                                     space.present)
            rest = None
            if insulating_atom_charge_constraint and bool(((charge != 0) | (counter != 0)).any()):
                # the levels of the atoms in the neutral cell, without charge on the cell or the sheet
                neutral = FourierSpace(self, {**data, 'counter_charge': torch.zeros_like(counter)}, positions)
                rest = self.minimum(response, neutral, torch.zeros_like(charge).to(space.volume))[2]
            state, response_energy, level = self.minimum(response, space, charge.to(space.volume), rest)
            electrostatic, observed = self.observe(space, state, positions, charge)
            energy = scatter_sum(node_energy, data['batch'], dim=0, dim_size=len(space.counts))
            energy = energy+electrostatic+response_energy
            inputs = [charge, counter, positions] if compute_force else [charge, counter]
            gradients = torch.autograd.grad(energy.sum(), inputs, create_graph=training, allow_unused=True)
        forces = None
        if compute_force:
            forces = -gradients[2] if gradients[2] is not None else torch.zeros_like(positions)
        fermi_level = -gradients[0]
        # dE/dQ along Q_cc = -Q, the voltage between the electrode and the counter charge
        cell_voltage = -fermi_level-(gradients[1] if gradients[1] is not None else torch.zeros_like(fermi_level))
        output = {
            'energy': energy,
            'forces': forces,
            'virials': None,
            'stress': None,
            **observed,
            'fermi_level': fermi_level,
            'cell_voltage': cell_voltage,
            'k_vectors': space.wave,
            'k_vectors_mask': space.mask,
            'k_vectors_grid_shape': torch.tensor(space.shape, device=positions.device),
        }
        # the states are read at the potential of each atom minus the Fermi level, held
        bias, _, coefficients, _, _, band_offset, opening, splitting, background = response
        aligned = (level-bias).detach()+band_offset
        if splitting is not None:
            moments = self.response.moments(coefficients, aligned, opening, background, splitting)*space.present
            output.update(magnetic_moments=space.unpack(moments), magnetic_moment=moments.sum(-1),
                          fourier_magnetization_density=point_modes(moments, space)*space.ngrid)
        labelled = data.get('band_edges_weight')
        labelled = labelled is not None and bool((labelled > 0).any())
        spectrum = data.get('dos')
        spectrum = spectrum is not None and spectrum.numel() > 0
        if band_edges or labelled or spectrum:
            count = ((self.band_edge_density or BAND_EDGE_DENSITY)*space.volume).clamp_max(BAND_EDGE_ELECTRONS)
            if band_edges or not training:
                below, above = self.response.band_edges(coefficients, aligned, opening, space.present, count,
                                                        splitting)
                output.update(valence_band_maximum=fermi_level-below, conduction_band_minimum=fermi_level+above,
                              band_gap=below+above)
            if labelled or spectrum:
                # the band labels are read from the Fermi level of the label, or from that of the model in a frame
                # without one or in a training stage without a Fermi level loss
                known = torch.zeros_like(fermi_level, dtype=torch.bool)
                apart = torch.zeros_like(fermi_level)
                if data.get('fermi_level') is not None and data.get('fermi_level_weight') is not None:
                    known = data['fermi_level_weight'].reshape(-1) > 0.
                    apart = torch.where(known, (fermi_level-data['fermi_level'].reshape(-1).to(fermi_level)).detach(),
                                        apart)
                placed = aligned+apart[:, None]*space.present
            if labelled:
                lower, upper = self.response.band_edges(coefficients, placed, opening, space.present, count,
                                                        splitting)
                level = torch.where(known, (fermi_level-apart).detach(), fermi_level)
                output['band_edges'] = torch.stack((level-lower, level+upper), -1)
            if spectrum:
                w = self.response.dos_width
                steps = len(self.response.dos_centers)//2
                taken = self.response.electrons(coefficients, placed, opening, background, steps, splitting)
                output.update(dos_electrons=(taken*space.present[..., None]).sum(1)/space.present.sum(-1, keepdim=True),
                              dos_energies=torch.arange(-steps, steps+1, device=level.device, dtype=level.dtype)*w,
                              dos_width=level.new_tensor(w), dos_electrons_mask=known | training)
        if dos:
            # the electrons every atom and the cell take up when the Fermi level moves by dos_energies
            steps = len(self.response.dos_centers)//2
            energies = torch.arange(-steps, steps+1, device=level.device, dtype=level.dtype)*self.response.dos_width
            curves = self.response.electrons(coefficients, aligned, opening, background, steps, splitting)
            output.update(atomic_electrons=space.unpack(curves), dos_energies=energies,
                          cell_electrons=(curves*space.present[..., None]).sum(1))
        if training and getattr(self, 'replay', None) is not None:
            output['replay'] = self.replay.loss(self.replay_head)
        return output

    def observe(self, space, state, positions, charge):
        """Electrostatic energy of a state, and its multipoles, dipole, vacuum potential and raw Fourier density and
        potential."""
        sigma, count = self.density_width, space.num_moments
        moments = state[..., :count]*state.new_tensor([sigma**l for l in component_orders(space.max_l)])
        carrier, regular = (space.expand(x) for x in coefficient_contributions(state, space))
        total_charge = state[..., 0].sum(-1)
        coarse = carrier/torch.where(space.coulomb > 0, -space.coulomb, 1.)[..., None]
        coarse = coarse+torch.stack(((space.k2 == 0)*(total_charge/space.volume)[:, None], torch.zeros_like(space.k2)),
                                    -1)
        dipole = moments[..., :1]*(space.pack(positions)-space.origin[:, None])
        dipole = (dipole+moments[..., 1:4] if count > 1 else dipole).sum(1)
        normal_dipole = (dipole*space.normal).sum(-1)
        deformation = space.coulomb*torch.view_as_complex(coarse.contiguous())-torch.view_as_complex(
            regular.contiguous())
        counter_energy = (space.volume*(space.counter_density.conj()*deformation).real.sum(-1)
                          + space.slab_factor*normal_dipole*space.counter_moment+space.counter_energy)
        electrostatic = (.5*space.volume*(coarse.square().sum(-1)*space.coulomb).sum(-1)
                         + .5*space.slab_factor*normal_dipole.square()-(dipole*space.external).sum(-1)
                         + counter_energy-(self.fermi_level_offset+space.vacuum_reference)*charge)
        smooth = torch.where(space.mask, torch.exp(-.5*sigma**2*space.k2), 1.)
        boundary = space.field-space.slab_factor*(normal_dipole+space.counter_moment)
        potential = (torch.view_as_complex((carrier+regular).contiguous())/smooth-space.coulomb*space.counter_density
                     + space.ramp(boundary, width=0.))
        return electrostatic, {
            'density_coefficients': space.unpack(upstream_basis(moments, space.max_l)),
            'dipole': dipole,
            'vacuum_potential': space.vacuum_level(state, self.response.num_sources),
            'fourier_density': coarse/smooth[..., None]*space.ngrid,
            'fourier_potential': torch.view_as_real(potential)*space.ngrid,
        }


def fit_neutral_atoms(frames):
    """phi_Z(k) of every element, a sum of Gaussians fitted to the proto potentials, the potentials of the superposed
    neutral atoms, of frames (cell, positions, numbers, proto modes). phi_Z(0) is the potential integral of the atom."""
    chosen, seen = [], {}
    for cell, positions, numbers, proto in frames:
        numbers = np.asarray(numbers, int)
        if len(chosen) < 32 or any(seen.get(int(z), 0) < 4 for z in numbers):
            chosen.append((np.asarray(cell, float), np.asarray(positions, float), numbers, np.asarray(proto, float)))
            for z in set(numbers.tolist()):
                seen[z] = seen.get(z, 0)+1
    if not chosen:
        raise ValueError('No frame carries fourier_proto_potential')
    elements = sorted(seen)
    bandwidth = min(np.pi*(n-1)/np.linalg.norm(a) for cell, *_, proto in chosen for n, a in zip(proto.shape[1:], cell))
    # from the resolution of the grids to the size of the largest atoms
    widths = np.geomspace(.7/bandwidth, 4., 16)
    size = len(elements)*len(widths)
    gram, rhs, square = np.zeros((size, size)), np.zeros(size), 0.
    for cell, positions, numbers, proto in chosen:
        shape = proto.shape[1:]
        modes = np.stack(np.meshgrid(*[np.rint(np.fft.fftfreq(n)*n) for n in shape], indexing='ij'), -1).reshape(-1, 3)
        waves = 2*np.pi*modes@np.linalg.inv(cell).T
        k2 = np.square(waves).sum(-1)
        use = (k2 > 0) & (k2 <= bandwidth**2)
        if not use.any():
            continue
        values = (proto[0]+1j*proto[1]).reshape(-1)[use]/np.prod(shape)
        structure = np.stack([np.exp(-1j*waves[use]@positions[numbers == z].T).sum(-1) for z in elements], -1)
        radial = np.exp(-.5*k2[use, None]*widths**2)
        design = (structure[:, :, None]*radial[:, None, :]).reshape(len(values), -1)/abs(np.linalg.det(cell))
        a, b = np.concatenate([design.real, design.imag]), np.concatenate([values.real, values.imag])
        gram += a.T@a
        rhs += a.T@b
        square += b@b
    weight = 1.e-4*np.sqrt(np.diag(gram)).mean()
    solution = np.linalg.solve(gram+weight**2*np.eye(size), rhs)
    residual = float(np.sqrt(max(square-2*solution@rhs+solution@gram@solution, 0.)/square))
    if residual > 1.e-2:
        raise ValueError(f'fourier_proto_potential does not match the atoms of its frames (residual {residual:.2g})')
    coefficients = solution.reshape(len(elements), len(widths))
    integrals = dict(zip(elements, coefficients.sum(1).tolist()))
    rows = dict(zip(elements, coefficients@np.exp(-.5*FORM_FACTOR_GRID[None]**2*widths[:, None]**2)/FIELD_CONSTANT))
    logging.info(f'Neutral atoms of {elements} from {len(chosen)} proto potentials (residual {residual:.1e}), '
                 f'potential integrals {[round(integrals[z], 2) for z in elements]} eV A^3')
    return integrals, rows


def band_edge_readings(dataset, width):
    """For every gapped frame with a density of states label: its volume, its band gap, and the holes and electrons
    of its smoothed label states up to each distance from the Fermi level."""
    frames = []
    for data in dataset:
        shape = getattr(data, 'dos_shape', None)
        gap = float(data.band_edges.reshape(-1)[1]-data.band_edges.reshape(-1)[0])
        if shape is None or int(shape[0]) == 0 or float(data.band_edges_weight) <= 0. or gap <= 0.:
            continue
        rows, bins = (int(n) for n in shape)
        states, energy = data.dos.reshape(rows, bins).double().sum(0), data.dos_energy.double()
        filled = torch.nonzero(states > 0.).reshape(-1)
        below, above = filled[energy[filled] < 0.], filled[energy[filled] > 0.]
        if (len(below) == 0 or len(above) == 0 or float(energy[above[0]]) > float(energy[-1])-1.
                or float(energy[below[-1]]) < float(energy[0])+1.):
            continue
        distance = torch.arange(0., float(min(energy[-1], -energy[0]))-2.*width, .01, dtype=torch.float64)
        held = states*(energy[1]-energy[0])
        # a vanishing ramp keeps the inverses of the counts single valued
        ramp = 1.e-12*torch.arange(len(distance), dtype=torch.float64)
        electrons, holes = ((sign*(held*(gaussian_step((sign*distance[:, None]-energy)/width)
                                         - gaussian_step(-energy/width))).sum(-1)+ramp).numpy() for sign in (1., -1.))
        volume = abs(float(torch.linalg.det(data.cell.reshape(3, 3).double())))
        frames.append((volume, gap, holes, electrons, distance.numpy()))
    return frames


def initialize_potential_response(model, args, train_loader, device):
    """Neutral atoms, Fermi level offset, band edge count and feature units of the response from the training data.

    The potential integrals of the neutral atoms are fitted to the proto potentials (fourier_proto_potential), or
    without them to the Fermi level and vacuum potential labels, and then train with the model. A label is used only
    if a stage trains it.
    """
    dataset = train_loader.dataset
    key = next(iter(args.heads.values()))['info_keys'].get('fourier_proto_potential')
    frames = []
    if key is not None:
        for atoms in ase.io.iread(args.train_file, index=':'):
            if key in atoms.info:
                frames.append((atoms.cell.array, atoms.positions, atoms.numbers, atoms.info[key]))
            if len(frames) >= 64:
                break
    if not frames and any(float(data.counter_charge) != 0. for data in dataset):
        raise ValueError('Frames with a counter charge need the neutral atoms of every element: give the proto '
                         'potentials of the training frames as fourier_proto_potential in info_keys')
    fermi, vacuum, middles = [], [], []
    for data in dataset:
        density = (data.node_attrs.sum(0).double()/abs(float(torch.linalg.det(data.cell.reshape(3, 3).double())))).tolist()
        if float(data.fermi_level_weight) > 0.:
            fermi.append((density, float(data.fermi_level)))
        if float(data.vacuum_potential_weight) > 0.:
            vacuum.append((density, float(data.vacuum_potential)))
        if float(data.band_edges_weight) > 0.:
            middles.append((density, float(data.band_edges.mean())))
    # an offset set by hand is kept
    offset = float(model.fermi_level_offset)
    computed = abs(offset-np.mean([label for _, label in fermi])) < 1.e-6 if fermi else offset == 0.
    trained = {name.removesuffix('_per_atom') for stage in args.train_schedule for name in stage['loss']}
    if 'fermi_level' not in trained:
        # the middles of the band edge labels stand for the Fermi level labels
        fermi = middles if 'band_edges' in trained else []
        if computed and not fermi:
            model.fermi_level_offset.zero_()
        logging.info('No stage trains the Fermi level, so its labels do not start the model: '
                     + (f'the middles of {len(fermi)} band edge labels stand for them' if fermi
                        else 'the Fermi level offset is 0 V' if computed else 'the Fermi level offset is kept as set'))
    if 'vacuum_potential' not in trained:
        vacuum = []
    with torch.no_grad():
        if frames:
            integrals, rows = fit_neutral_atoms(frames)
            for i, z in enumerate(model.atomic_numbers.tolist()):
                model.vacuum_reference_integrals[i] = -integrals.get(z, 0.)
                if z in rows:
                    model.neutral_atom_form_factors[i] = torch.as_tensor(rows[z])
            if computed and fermi:
                reference = float(np.mean([np.dot(density, model.vacuum_reference_integrals.tolist())
                                           for density, _ in fermi]))
                model.fermi_level_offset.fill_(float(np.mean([label for _, label in fermi]))-reference)
                logging.info(f'Fermi level offset {float(model.fermi_level_offset):.4f} V: the mean label '
                             f'{np.mean([label for _, label in fermi]):.4f} less the mean vacuum reference '
                             f'{reference:.4f} V')
        elif fermi or vacuum:
            offset = float(model.fermi_level_offset)
            a = np.array([[float(computed), *density] for density, _ in fermi]+[[0., *density] for density, _ in vacuum])
            b = np.array([label-(0. if computed else offset) for _, label in fermi]+[label for _, label in vacuum])
            solution = np.linalg.lstsq(a, b, rcond=None)[0]
            fitted = torch.as_tensor(solution[1:]).to(model.vacuum_reference_integrals)
            del model.vacuum_reference_integrals
            model.vacuum_reference_integrals = nn.Parameter(fitted)
            if computed:
                model.fermi_level_offset.fill_(float(solution[0]))
            logging.info(f'No proto potentials: potential integrals of the neutral atoms of '
                         f'{model.atomic_numbers.tolist()} fitted to {len(fermi)} Fermi level and {len(vacuum)} vacuum '
                         f'potential labels, {[round(float(x), 2) for x in solution[1:]]} V A^3, Fermi level offset '
                         f'{float(model.fermi_level_offset):.4f} V; they train with the model')
    if model.band_edge_density is None:
        # the count with which the states of DFT return its band gaps most closely
        both = {'band_edges', 'dos'} <= trained
        frames = band_edge_readings(train_loader.dataset, model.response.dos_width) if both else []
        if frames:
            def reading(density):
                return np.array([np.interp(count, holes, distance)+np.interp(count, electrons, distance)-gap
                                 for volume, gap, holes, electrons, distance in frames
                                 for count in [min(density*volume, BAND_EDGE_ELECTRONS)]])
            densities = np.exp(np.linspace(np.log(1.e-7), np.log(1.e-2), 461))
            model.band_edge_density = float(min(densities, key=lambda density: np.mean(reading(density)**2)))
            errors = reading(model.band_edge_density)
            logging.info(f'Band edge count {model.band_edge_density:.3g} electrons per A^3 of the cell: the count with '
                         f'which the states of DFT return the band gaps of {len(frames)} gapped training frames most '
                         f'closely, to {1e3*np.sqrt(np.mean(errors**2)):.0f} meV RMSE (mean {1e3*errors.mean():+.0f} '
                         f'meV, largest {1e3*np.abs(errors).max():.0f} meV): the band gap error of a model whose '
                         f'density of states is exact')
        else:
            model.band_edge_density = BAND_EDGE_DENSITY
            logging.info(f"Band edge count {model.band_edge_density:.2e} electrons per A^3, the default: "
                         + ("no gapped training frame has a density of states label that holds both its band edges"
                            if both else "no stage trains both the band edges and the density of states"))
    scalar, vector, count = (torch.zeros_like(model.response.scalar_unit),
                             torch.zeros_like(model.response.vector_unit), 0.)
    for i, batch in enumerate(train_loader):
        if i*train_loader.batch_size >= 64:
            break
        data = batch.to(device).to_dict()
        with torch.enable_grad():
            ctx = prepare_graph(data)
            _, scalars, vectors = model.backbone(data, ctx)
        scalars, vectors = model.response.mix(scalars, vectors)
        scalar += torch.asinh(scalars).square().sum(0).detach()
        vector += vectors.square().mean(-1).sum(0).detach()
        count += len(scalars)
    model.response.scalar_unit.copy_((1.+scalar/count).sqrt())
    model.response.vector_unit.copy_((1.+vector/count).sqrt())
