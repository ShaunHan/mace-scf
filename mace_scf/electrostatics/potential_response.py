import functools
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
from torch.nn import functional as F

from .atomic_response import (ENERGY_RANGE, ENERGY_ROOM, INSULATING_LEVEL_RANGE, RESOLUTION, AtomicResponse,
                              gaussian_step, thermal_widths)
from .exchange import Exchange, SpinResponse, largest, self_consistent, splitting_of, starting_states
from .fourier_space import (FORM_FACTOR_GRID, FourierSpace, amplitude_spectrum, coefficient_contributions,
                            component_orders, conduction_density, conduction_projection, moment_projection,
                            point_modes, upstream_basis)
from .hubbard import HubbardU
from .hybridization import BLOCH_LENGTH, Hybridization
from .iterative import minimum as iterative_minimum

# most electrons (e) between a band edge and the Fermi level of a cell, half a state
BAND_EDGE_ELECTRONS = 1.
# band edge count per volume (e/A^3) of a model whose training data have no density of states label
BAND_EDGE_DENSITY = 7.5e-5
# steps of the moments of a training frame towards those of the model, from those of DFT and from a total moment alone,
# and how far (Bohr magnetons) they may go without leaving the state of DFT
TRAINING_STEPS, TOTAL_STEPS, TRAINING_REACH = 2, 5, 1.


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


def repeated(values, times):
    return values.detach().repeat(times, *[1]*(values.ndim-1))


def copies(data, times):
    """The frames of a batch several times, one copy of the batch after the other."""
    atoms, frames = len(data['batch']), len(data['ptr'])-1
    copy = torch.arange(times, device=data['batch'].device)[:, None]
    many = {key: repeated(values, times) for key, values in data.items() if torch.is_tensor(values) and values.ndim}
    many['edge_index'] = (data['edge_index'][:, None]+atoms*copy).flatten(1)
    many['batch'] = (data['batch']+frames*copy).flatten()
    many['ptr'] = torch.cat((data['ptr'][:1], (data['ptr'][1:]+atoms*copy).flatten()))
    return many


def screened_moments(charges, d0, screening):
    root, y, z = screening
    return d0+root*(z-(y@charges[..., None]).squeeze(-1))


def solve_charges(effective, drive, fixed, slope, bias, target, mask, conduction=None):
    """Charges of the responses linearized as fixed + slope (bias + phi - mu), at total charge target.

    With conduction = (states, electrons), the excited state: the sites states (a mask) are conduction states, lie
    gap lower and hold electrons in all, which sets the gap, the quasi-Fermi level splitting, returned too.
    """
    operator = torch.eye(mask.shape[-1], dtype=effective.dtype, device=effective.device)+slope[..., None]*effective
    columns = (fixed+slope*(bias+drive), slope) if conduction is None else (fixed+slope*(bias+drive), slope,
                                                                            slope*conduction[0])
    solved = torch.linalg.solve(operator, torch.stack(columns, -1))
    mu = ((solved[..., 0]*mask).sum(-1)-target)/(solved[..., 1]*mask).sum(-1)
    charges = (solved[..., 0]-mu[:, None]*solved[..., 1])*mask
    if conduction is None:
        return charges, mu
    # the charges and mu fall linearly with the gap; a cell without conduction states has none
    states, electrons = conduction
    shift = (solved[..., 2]*mask).sum(-1)/(solved[..., 1]*mask).sum(-1)
    moved = (solved[..., 2]-shift[:, None]*solved[..., 1])*mask
    gap = ((charges*states).sum(-1)+electrons)/((moved*states).sum(-1)+(states.sum(-1) == 0))
    return charges-gap[:, None]*moved, mu-gap*shift, gap


def reserve_solvers(device):
    """Creates the cuSOLVER and cuBLAS handles of this thread and of the autograd thread while the GPU is empty."""
    if torch.device(device).type != 'cuda':
        return
    torch.backends.cuda.preferred_linalg_library('cusolver')
    matrix = torch.eye(512, dtype=torch.float64, device=device, requires_grad=True)
    torch.linalg.solve(matrix@matrix, torch.ones(512, 1, dtype=torch.float64, device=device)).sum().backward()


class PotentialResponse(ScaleShiftMACE):
    """MACE whose atoms carry a local density of states and multipole response, at the minimum of the energy for a
    given total charge, counter charge and field. An atom holds the formal charge of its element (MACE-SCF's
    atomic_formal_charges) and the charge of its states from its neutral level to its level. The atoms of the
    elements without a formal charge share what the formal charges of their frame leave over, so that the charges of
    a frame add up to zero before its states answer. The states fill with the Fermi-Dirac function at the electronic
    temperature of a frame (electronic_temperature, K, zero by default), and the excited electrons of a frame
    (excited_electrons) fill the states its ground state leaves empty up to their own quasi-Fermi level, as charges
    as wide as their elements make them. With excitation_opening, the band opening of an excited atom grows with the
    holes and the electrons that it holds (minimum).

    An electronic state of a frame is an occupation of these bands. The state number excited_state of the excited
    electrons leaves out the levels next to the Fermi level (higher_states): S1, S2, ... of a molecule. With exchange,
    the moments of the atoms are variables of the energy beside the charges, and at its minima, the magnetic states of
    the frame, they are the moments of the bands that their exchange field splits (Exchange, SpinResponse). The moments
    that a frame starts from (initial_magmoms) select the minimum. total_magnetic_moment holds the electrons of the spin
    up minus those of the spin down fixed: 2 for T1 of a molecule, with excited_state = 2, 3, ... for T2, T3, ... With
    hubbard_u, the U of DFT+U is an input of every atom (HubbardU)."""

    newton_steps, newton_tolerance = 200, 1.e-6
    # how the linear equations of the Newton steps of the minimum are solved. 'direct': by factorizing the matrix of
    # the charges, whose cost grows with the cube of the atoms of a frame. 'iterative': by conjugate gradients on the
    # charges and multipoles (iterative.minimum), without a matrix, whose cost grows with the atoms: the same minimum
    # to the tolerance of the Newton steps, for frames of many atoms
    newton_linear_solver = 'direct'
    # how the orbital term sums the energies of its states. 'dense': by diagonalizing the matrix of all orbitals of a
    # frame, whose cost grows with the cube of its atoms. 'sparse': from the sets of bonded atoms of a frame, each on
    # its own, the large ones without a diagonalization (Hybridization.spectral_sums): the same sum, to the tolerance
    # of sparse_spectrum, for frames of many atoms
    hybridization_solver = 'dense'
    # the structure factors of the iterative solver: 'tables' of the cosines and sines of every atom at every plane
    # wave, a 'mesh' with fast Fourier transforms (FourierMesh), whose cost grows with the atoms and the volume and
    # not with their product, or 'auto', a mesh for the frames whose tables are large
    structure_factors = 'auto'
    # mesh points along each axis that carry an atom, for the energy and for the linear solves, and mesh points per
    # plane wave along each axis (FourierMesh)
    mesh_width, mesh_solver_width, mesh_oversampling = 10, 6, 2.

    def __init__(self, density_width=1.5, kspace_cutoff_factor=1., fermi_level_offset=0.,
                 short_range_potential=True, energy_range=ENERGY_RANGE, smearing_width=RESOLUTION,
                 band_edge_density=None, max_l=1, completion_max_l=None, spin_polarized=False, vector_layers=None,
                 atomic_formal_charges=None, hybridization=False, bloch_length=BLOCH_LENGTH,
                 excitation_opening=False, exchange=False, hubbard_u=False, **kwargs):
        super().__init__(keep_last_layer_irreps=True, **kwargs)
        irreps = o3.Irreps(str(self.products[0].linear.irreps_out))
        # the response reads the scalars and vectors; higher irreps of the backbone (2e, ...) feed its energy alone
        if not {o3.Irrep('0e'), o3.Irrep('1o')} <= {ir for _, ir in irreps}:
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
        formal = torch.zeros(num_elements) if atomic_formal_charges is None else torch.tensor(atomic_formal_charges)
        self.register_buffer('atomic_formal_charges', formal.to(torch.get_default_dtype()))
        # potential integrals and form factors of the neutral atoms (initialize_potential_response)
        self.register_buffer('vacuum_reference_integrals', torch.zeros(num_elements))
        self.register_buffer('neutral_atom_form_factors', torch.zeros(num_elements, len(FORM_FACTOR_GRID)))
        # a counter charge overlaps the neutral atoms, except in constant potential MD
        self.counter_charge_overlap = True
        # band edge count per volume (e/A^3), fitted to the density of states labels when not given
        self.band_edge_density = None if band_edge_density is None else float(band_edge_density)
        self.response = (SpinResponse if exchange else AtomicResponse)(
            irreps.count('0e'), irreps.count('1o'), int(self.num_interactions), num_elements, len(sources),
            energy_range=energy_range, smearing_width=float(smearing_width), max_l=self.max_l,
            completion_max_l=self.completion_max_l, spin_polarized=spin_polarized and not exchange,
            vector_layers=vector_layers, excitation_opening=excitation_opening)
        self.exchange = Exchange(float(self.r_max), num_elements, self.response.chemical_scalar.out_features) \
            if exchange else None
        self.hubbard = HubbardU(self.atomic_numbers.tolist(), irreps.count('0e')) if hubbard_u else None
        # the states of bonded atoms hybridize through orbitals up to the order of the moments, s and p
        self.hybridization = Hybridization(float(self.r_max), self.atomic_numbers.tolist(),
                                           self.response.chemical_scalar.out_features,
                                           max_l=self.max_l, num_basis=self.radial_embedding.out_dim,
                                           bloch_length=bloch_length) if hybridization else None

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
        """Local energies and the scalar and vector features of all layers. data gets the Hubbard U of every atom."""
        node_attrs = data['node_attrs']
        if hasattr(self, 'foundation_element_map'):
            node_attrs = node_attrs@self.foundation_element_map
            numbers = self.foundation_atomic_numbers
        else:
            numbers = self.atomic_numbers
        num_atoms_arange = torch.arange(len(node_attrs), device=node_attrs.device)
        node_heads = torch.zeros_like(num_atoms_arange)
        node_feats, hubbard = self.node_embedding(node_attrs), getattr(self, 'hubbard', None)
        if hubbard is not None:
            data['hubbard_u'] = hubbard(ctx.lengths, data)
            node_feats = node_feats+hubbard.features(data)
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
        if hubbard is not None:
            node_energy = node_energy+hubbard.energies(data)
        if getattr(self, 'pair_repulsion', False):
            node_energy = node_energy+self.pair_repulsion_fn(ctx.lengths, node_attrs, data['edge_index'], numbers)
        scalars, vectors = zip(*[self.node_features(feats, slices)
                                 for feats, slices in zip(node_feats_list, self.feature_slices)])
        return node_energy, torch.cat(scalars, -1), torch.cat(vectors, -2)

    def promoted(self, response, space, level, charge, formal, reach, thermal, electrons, skipped, moment, spins):
        """The electrons of the excited frames, or of the frames that hold their total moment, that have a Fermi level
        of their own, from the levels level of the ground state: the function of AtomicResponse.promotion, the excited
        frames, the sites that these electrons fill, their number on every atom in the ground state and in all, what
        the squared width of their charge has above that of the atoms, and what a carrier adds to the band opening."""
        bias, _, coefficients, _, _, band_offset, opening, splitting, background = response
        mask, aligned = space.present, None if moment is None else ~torch.isnan(moment)[:, None]
        origin = self.response.origin(bias, band_offset)*mask
        # the electrons of the spin up of a frame that holds its total moment, beyond half of the neutral atoms'
        total = None if moment is None else .5*(moment+formal-charge)
        occupied = self.response.promotion(coefficients, opening, background, origin, level, mask, splitting, reach,
                                           thermal, skipped, None if moment is None else (*spins, total[:, None]))
        excited = aligned if electrons is None else (electrons != 0.)[:, None]
        if aligned is not None:
            excited = excited | aligned
        held = mask[:, :int((mask.sum(-1)*excited[:, 0]).max())]*excited
        attrs = space.attrs[:, :held.shape[1]]
        resting = occupied(level)[0]*mask*excited
        carriers = resting.sum(-1) if electrons is None else electrons+resting.sum(-1)
        extent = self.response.conduction_extent(attrs, self.density_width)
        growth = self.response.excitation_opening(attrs)
        growth = None if growth is None else growth*held
        if aligned is not None:
            # the electrons of the spin up are charges as wide as the others, and they open no bands
            carriers = torch.where(aligned[:, 0], total, carriers)
            extent, growth = extent*~aligned, None if growth is None else growth*~aligned
        return occupied, excited, held, resting, carriers, extent, growth

    def minimum(self, response, space, charge, reach=None, thermal=None, electrons=None, skipped=None, moment=None,
                spins=None, training=False):
        """Minimum of the energy of the responses at total charge charge, by damped Newton steps on its concave dual
        D(p, mu) = -p.Kp/2 - mu Q - sum_i A_i(b_i + v_i - (Kp)_i - mu). Returns the state, the energy of the response,
        the levels of the atoms and, of an excited state, their ground levels with the splitting and (of a fixed total
        moment) the moment of every atom, and the charges of the conduction states.

        With reach, the states of an atom further than reach (eV) from its neutral level keep the electrons of
        the neutral atom: the deep bands of an insulating atom stay closed, the states near the neutral level of every
        atom answer as trained (insulating atom charge constraint). With thermal (thermal_widths), the states fill
        with the Fermi-Dirac function at an electronic temperature.

        With electrons X (cells,), the excited state: X more electrons fill the conduction states of the atoms, those
        their ground state leaves empty. The conduction states of an atom are a site of their own after the atoms:
        their charge is a Gaussian as wide as their element makes it (conduction_extent), and they lie at the level
        delta - gap of the potential which that Gaussian meets, gap the quasi-Fermi level splitting. In the dual the
        atoms lose the electrons x_i of their conduction states, the conduction states hold them with A_i = -int x_i
        over their level, and it gains gap (X + X_0), X_0 the sum of the x_i in the ground state; gap = dE/dX.

        The bands of DFT move apart as they are excited, which the bands of the ground state alone cannot do. In a
        model with an excitation opening the band opening of an excited atom is therefore wider by g n_i: n_i =
        h_i + e_i are its carriers, the holes h_i that its states hold beyond those of the ground state and the
        electrons e_i that its conduction states hold beyond them, and g is what a carrier adds, by the element of
        the atom (AtomicResponse.excitation_opening, V/e). Its states lie g n_i/2 lower and its conduction states
        g n_i/2 higher, and the energy gains sum_i g n_i^2/4, convex in the charges of the two sites of the atom. It
        vanishes with X: the ground state does not feel it.

        With skipped (cells, 2), a higher excited state, whose holes and electrons skip as many levels below and above
        the Fermi level. With moment (cells,), NaN where it is free, the total moment M (Bohr magnetons) of a frame is
        fixed: the electrons of the spin up (spins, AtomicResponse.promotion), (N + M)/2 of N, have a Fermi level of
        their own in place of the conduction states, and gap is its distance from that of the spin down.
        """
        bias, dd_dE, coefficients, d0, amplitudes, band_offset, opening, splitting, background = response
        mask, size, count = space.present, space.size, space.num_moments
        kernel, drive = space.multipole_terms()
        spectrum = amplitude_spectrum(amplitudes, space)
        applied = moment_projection(spectrum, space).transpose(1, 2).flatten(1)
        orders = torch.tensor(component_orders(space.max_l)[1:], dtype=torch.long, device=mask.device)-1
        dd_dE, d0 = dd_dE[..., orders].transpose(1, 2).flatten(1), d0.transpose(1, 2).flatten(1)
        effective, drive_q, screening = screen_moments(kernel, applied+drive, dd_dE, d0, size)
        drive_q = drive_q*mask
        base = (bias+drive_q)*mask
        origin = self.response.origin(bias, band_offset)*mask
        formal = space.attrs@self.atomic_formal_charges
        # the atoms without a formal charge share what the formal charges of their frame leave over
        rest = mask*(formal == 0.)
        formal = formal-rest*formal.sum(-1, keepdim=True)/rest.sum(-1, keepdim=True).clamp(min=1.)
        # the electrons with a Fermi level of their own, of an excited state
        occupied = carriers = None

        def charges_at(delta, gap=None):
            """Charge and density of states of every atom at the level delta from its neutral level: its formal
            charge and the charge of its states. With gap, of every site of the excited state: the atoms, in an
            excited cell without the electrons of their conduction states, then the conduction states, at their level
            delta - gap, and the electrons these hold in all."""
            dq, states = self.response.charge(coefficients, delta[:, :size]+origin, opening, background, origin,
                                              splitting, reach, thermal)
            if gap is None:
                return formal+dq, states
            resting, resting_states, _ = occupied(delta[:, :size])
            filled, filled_states, _ = occupied(delta[:, size:]-gap[:, None], 1, held.shape[1])
            return (torch.cat((formal+dq+resting*excited, -filled*held), 1),
                    torch.cat((states-resting_states*excited, filled_states*held), 1), (filled*held).sum(-1))

        def energy_at(delta, gap=None):
            """Integral of the charge of every atom over its level, from its neutral level to delta. With gap, of
            every site of the excited state."""
            level = delta[:, :size]
            energy = formal*level+self.response.energy(coefficients, level+origin, origin, opening, background,
                                                       splitting, reach, thermal)
            if gap is None:
                return energy
            return torch.cat((energy+occupied(level)[2]*excited,
                              -occupied(delta[:, size:]-gap[:, None], 1, held.shape[1])[2]*held), 1)

        def dual(p, mu, kp, gap=None):
            delta = (base-kp-mu[:, None])*mask
            value = -.5*(p*kp).sum(-1)-mu*charge-(energy_at(delta, gap)*mask).sum(-1)
            return value if gap is None else value+gap*carriers

        def linearized(delta, gap=None):
            """Charges, mu and gap of the responses linearized at the level delta and gap, the charges there and the
            electrons of the conduction states."""
            if gap is None:
                dq, n = charges_at(delta)
                return *solve_charges(effective, drive_q, (dq-n*delta)*mask, n*mask, bias, charge, mask), None, \
                    dq*mask, None
            dq, n, filled = charges_at(delta, gap)
            return (*solve_charges(effective, drive_q, (dq-n*(delta-gap[:, None]*conducting))*mask, n*mask, bias,
                                   charge, mask, (conducting, carriers)), dq*mask, filled)

        def ascend(p, mu, gap=None):
            """Damped Newton steps on the dual from the charges p and mu, and the gap of the excited state."""
            kp = (effective@p[..., None]).squeeze(-1)
            value = dual(p, mu, kp, gap)
            for steps in range(1, self.newton_steps+1):
                target, target_mu, target_gap, dq, filled = linearized((base-kp-mu[:, None])*mask, gap)
                dp, dmu = target-p, target_mu-mu
                kdp = (effective@dp[..., None]).squeeze(-1)
                slope = ((dq-p)*kdp).sum(-1)+(dq.sum(-1)-charge)*dmu
                if gap is not None:
                    dgap = target_gap-gap
                    slope = slope+(carriers-filled)*dgap
                t = torch.ones_like(mu)
                for _ in range(40):
                    trial = dual(p+t[:, None]*dp, mu+t*dmu, kp+t[:, None]*kdp, None if gap is None else gap+t*dgap)
                    accept = (trial >= value+1.e-4*t*slope) | (slope <= 1.e-12*(1.+value.abs()))
                    if bool(accept.all()):
                        break
                    t = torch.where(accept, t, .5*t)
                p, mu, kp = p+t[:, None]*dp, mu+t*dmu, kp+t[:, None]*kdp
                change = float((t[:, None]*(kdp+dmu[:, None])*mask).abs().max())
                if gap is not None:
                    gap = gap+t*dgap
                    change = max(change, float((t*dgap).abs().max()))
                value = trial if bool(accept.all()) else dual(p, mu, kp, gap)
                if change < self.newton_tolerance:
                    break
            if change > 1.e3*self.newton_tolerance:
                logging.warning(f'Newton solve of the levels stopped after {steps} steps with a level change of '
                                f'{change:.2e} V')
            return p, mu, kp, gap

        def settled(p, mu, kp, gap, orders=1):
            """Values of the solve, derivatives of the responses linearized at its levels, exact to one order more
            with every step: charges, mu, gap and the levels."""
            level = ((base-kp-mu[:, None])*mask).detach()
            for _ in range(orders):
                charges, mu, gap = (None if x is None else x.detach()+(new-new.detach())
                                    for x, new in zip((p, mu, gap), linearized(level, gap)))
                level = (bias+drive_q-(effective@charges[..., None]).squeeze(-1)-mu[:, None])*mask
            return charges, mu, gap, level
        with torch.no_grad():
            # from the last minimum at these positions, or the responses linearized at the neutral levels
            p, mu = space.solutions.get('ground') or linearized(torch.zeros_like(mask))[:2]
            p, mu, kp, gap = ascend(p, mu)
            space.solutions['ground'] = p, mu
        # an excited state uses the levels of its ground state beyond the stationary energy: the forces of the forces
        # need their second derivatives
        charges, mu, gap, level = settled(p, mu, kp, gap, 2 if training and (
            electrons is not None or moment is not None) else 1)
        sites, excitation, wide, growth = size, None, None, None
        if electrons is not None or moment is not None:
            # the conduction states are those the ground state leaves empty, on the atoms of the excited cells; the
            # excited state starts from the ground state
            ground = level
            occupied, excited, held, resting, carriers, extent, growth = self.promoted(
                response, space, level, charge, formal.sum(-1), reach, thermal, electrons, skipped, moment, spins)
            states = held.shape[1]
            sites, conducting = size+states, torch.cat((torch.zeros_like(mask), held), 1)
            cross, own, drive_c = space.conduction_states(extent, held)

            def sited(atoms, added):
                """The rows of the atoms, (component, atom), with those of the conduction states after the charges."""
                return torch.cat((atoms[:, :size], added, atoms[:, size:]), 1)
            kernel = sited(sited(kernel.transpose(1, 2), cross.transpose(1, 2)).transpose(1, 2),
                           sited(cross, own).transpose(1, 2))
            drive, applied = sited(drive, drive_c), sited(applied, conduction_projection(spectrum, space))
            if growth is not None:
                # the band opening grows with the carriers of every atom: the charge of its states less that of its
                # conduction states (pair), beyond those of the ground state (before)
                before = torch.cat((charges+resting, -resting[:, :states]), 1)
                each = torch.eye(states, dtype=mask.dtype, device=mask.device)
                pair = torch.cat((F.pad(each, (0, size-states)), -each), 1)
                wider = (pair.t()*.5*growth[:, None])@pair
                rest = kernel.shape[-1]-sites
                kernel = kernel+F.pad(wider, (0, rest, 0, rest))
                drive = drive+F.pad((wider@before[..., None]).squeeze(-1), (0, rest))
            effective, drive_q, screening = screen_moments(kernel, applied+drive, dd_dE, d0, sites)
            mask, bias = torch.cat((mask, held), 1), torch.cat((bias, bias[:, :states]), 1)
            drive_q = drive_q*mask
            base = (bias+drive_q)*mask
            with torch.no_grad():
                p, mu, kp, gap = ascend(*space.solutions.get('state') or (
                    torch.cat((p+resting, -resting[:, :states]), 1), mu, torch.zeros_like(mu)))
                space.solutions['state'] = p, mu, gap
            charges, mu, gap, level = settled(p, mu, kp, gap)
            wide = charges[:, size:]
            # the splitting of every atom, from its level to that of its conduction states, and with a fixed total
            # moment its electrons of the spin up less those of the spin down
            excitation = (ground, F.pad((level[:, :states]-level[:, size:]+gap[:, None])*held, (0, size-states)),
                          charges[:, :size]-formal-F.pad(wide, (0, size-states)))
        moments = charges if screening is None else torch.cat((charges, screened_moments(charges, d0, screening)), -1)
        field = applied+drive-(kernel@moments[..., None]).squeeze(-1)
        energy = ((charges*level-energy_at(level, gap)-bias*charges).sum(-1)
                  + .5*((moments[:, sites:]-d0)*field[:, sites:]).sum(-1)-(moments*applied).sum(-1))
        if gap is not None:
            energy = energy+gap*carriers
        if growth is not None:
            moved = charges-before
            energy = energy+.25*(growth*(moved[:, :states]-moved[:, size:]).square()).sum(-1)
        atoms = moments if wide is None else torch.cat((moments[:, :size], moments[:, sites:]), 1)
        state = torch.cat((atoms.reshape(len(atoms), count, size).transpose(1, 2), amplitudes), -1)
        return state, energy, level[:, :size], excitation, wide

    def hybridized(self, chemical, response, level, space, data, ctx, training):
        """Energy that the orbitals of the atoms gain from hybridizing with those of bonded atoms, at the levels of the
        minimum: a band state lies at its place below the level of its atom, the Fermi level."""
        bias, _, coefficients, _, _, band_offset, opening, splitting, _ = response
        band, place = self.response.spin_states(
            coefficients, self.response.places(level+self.response.origin(bias, band_offset), opening), splitting)
        w = self.response.dos_width
        return self.hybridization(chemical, space.attrs, space, data['edge_index'], ctx.vectors, ctx.lengths,
                                  data['unit_shifts'], band, place, w, training, self.hybridization_solver)

    def higher_states(self, data, features, index, **options):
        """The index-th excited state (cells,) of every cell: the levels (cells, 2) that it skips below and above the
        Fermi level, and its moments. features is what the backbone gives for the atoms.

        An excited state of a molecule has a hole in its k-th level below the Fermi level and an electron in its l-th
        level above it: k = l = 1 in the first, and the others follow by their energy. A pair lies above the k l - 1
        pairs of levels nearer to the Fermi level: only those with k l <= index are solved, as one batch of copies."""
        top, batch = int(index.max()), data['batch']
        pairs = index.new_tensor([(k, l) for k in range(1, top+1) for l in range(1, top+1) if 1 < k*l <= top])
        # a cell whose state lies below a pair stays in its first state
        skipped = (pairs[:, None]-1.)*(pairs.prod(-1)[:, None] <= index)[..., None]
        states = self.forward({**copies(data, len(pairs)), 'skipped_levels': skipped.flatten(0, 1),
                               'features': [repeated(values, len(pairs)) for values in features]}, **options)
        energies = states['energy'].reshape(len(pairs), -1).masked_fill(skipped.sum(-1) == 0., float('inf'))
        chosen = energies.argsort(0).gather(0, (index-2).clamp(min=0)[None])[0]
        moments = states['relaxed_moments']
        if moments is not None:
            atoms = torch.arange(len(batch), device=batch.device)
            moments = moments.reshape(len(pairs), len(batch), -1)[chosen[batch], atoms]
        return skipped[chosen, torch.arange(len(index), device=index.device)], moments

    def relaxed_moments(self, energy_of, coupling, moments, total, data, training, relax):
        """The moments (atoms, components) of the state that every frame has from its start moments, and its energy: the
        minimum where they are those of the split bands (self_consistent). energy_of gives the energy at an exchange
        field. A fixed total moment without moments of the atoms starts spread over them.

        The labels of a training frame are those of the state of DFT. Its moments take a few steps from those of DFT to
        those of the bands, which teach the model that this state is such a minimum, and stay at those of DFT where
        these steps would leave the state. The frames with magnetic forces keep the moments that DFT was held at."""
        batch, graphs = data['batch'], len(data['ptr'])-1

        @torch.no_grad()
        def evaluate(moments):
            field = coupling.field(moments).requires_grad_(True)
            with torch.enable_grad():
                energy = energy_of(field)
                answer = -2.*torch.autograd.grad(energy.sum(), field)[0]
            return energy.detach()+scatter_sum(coupling.energy(moments), batch, dim=0, dim_size=graphs), answer
        if not relax:
            return moments, evaluate(moments)[0]
        start, steps = moments, batch.new_full((graphs,), TRAINING_STEPS if training else 200)
        if total is not None:
            spread = (largest(moments, batch, graphs) < 1.e-3)*total.nan_to_num()/data['ptr'].diff()
            start = torch.cat((moments[:, :-1], moments[:, -1:]+spread[batch][:, None]), 1)
            if training:
                steps = torch.where(spread == 0., steps, TOTAL_STEPS)
        relaxed, energy, change = self_consistent(evaluate, coupling, start, batch, graphs, steps)
        if training:
            held = (data['magnetic_forces_weight'] > 0.) | (data['fourier_magnetization_density_weight'] > 0.) & (
                largest(relaxed-start, batch, graphs) > TRAINING_REACH)
            relaxed = torch.where(held[batch][:, None], start, relaxed)
        elif change > 1.e-3:
            logging.warning(f'Self-consistent moments stopped with a change of {change:.1e} Bohr magnetons')
        return relaxed, energy

    def forward(self, data, training=False, compute_force=True, compute_virials=False, compute_stress=False,
                return_band_properties=False, dos=False, insulating_atom_charge_constraint=False,
                insulating_level_range=INSULATING_LEVEL_RANGE, relax_moments=True, exchange_constants=False, **kwargs):
        if compute_virials or compute_stress:
            raise NotImplementedError('PotentialResponse computes no stress')
        if data['positions'].is_cuda and torch.backends.cuda.preferred_linalg_library().name != 'Cusolver':
            torch.backends.cuda.preferred_linalg_library('cusolver')
        with torch.enable_grad():
            data = dict(data)
            charge = data['total_charge'].reshape(-1).clone().requires_grad_(True)
            counter = data['counter_charge'].reshape(-1).clone().requires_grad_(True)
            data['counter_charge'] = counter
            # electrons promoted to the conduction states, of an excited state
            electrons = data.get('excited_electrons')
            if electrons is not None and bool((electrons != 0.).any()):
                electrons = electrons.reshape(-1).clone().requires_grad_(True)
            else:
                electrons = None
            # the total moment of the frames that hold it fixed, NaN in the others
            total, exchange = data.get('total_magnetic_moment'), getattr(self, 'exchange', None)
            total = None if total is None or bool(total.isnan().all()) else total.reshape(-1)
            if total is not None and exchange is None:
                raise ValueError('total_magnetic_moment needs a model with exchange, whose energy knows the spins')
            ctx = prepare_graph(data)
            positions, batch = ctx.positions, data['batch']
            features = data.get('features') or self.backbone(data, ctx)
            node_energy, scalars, vectors = features
            iterative = self.newton_linear_solver == 'iterative'
            if not iterative and self.newton_linear_solver != 'direct':
                raise ValueError(f'newton_linear_solver is direct or iterative, not {self.newton_linear_solver}')
            space = FourierSpace(self, data, positions, mesh=iterative and {
                'auto': 'auto', 'mesh': True, 'tables': False}[self.structure_factors])
            chemical, vector = self.response.features(space.pack(scalars), space.pack(vectors))
            reach = insulating_level_range if insulating_atom_charge_constraint else None
            # the states fill with the Fermi-Dirac function at the electronic temperature (K) of each frame
            temperature, thermal = data.get('electronic_temperature'), None
            if temperature is not None and bool((temperature > 0.).any()):
                thermal = thermal_widths(self.response.dos_width, temperature.reshape(-1, 1).to(space.volume))

            def solved(field, skipped, final=False):
                """The minimum over the charges at the exchange field of the atoms and with the skipped levels: its
                energy without that of the backbone and the exchange, and of the final state also the response and
                what the state gives."""
                spins, polarization = None, 0.
                if field is None:
                    response = self.response(chemical, vector, space.attrs, space.present)
                else:
                    response, spins, polarization = self.response(
                        chemical, vector, space.attrs, space.present, alone,
                        *map(space.pack, (splitting_of(field), coupling.environment(field))))
                    polarization = polarization.sum(-1)
                minimum = functools.partial(iterative_minimum, self, consumed=self.hybridization is not None) \
                    if iterative else self.minimum
                filled = response if field is None and skipped is None else (
                    *response[:2], self.response.closed(response[2]), *response[3:])
                state, energy, level, excitation, wide = minimum(
                    filled, space, charge.to(space.volume), reach, thermal,
                    None if electrons is None else electrons.to(space.volume), skipped, total, spins,
                    training and final)
                electrostatic, observed = self.observe(space, state, positions, charge, wide, final)
                energy = energy+electrostatic+polarization
                if self.hybridization is not None:
                    # the orbitals of an excited state hybridize as those of its ground state
                    energy = energy+self.hybridized(chemical, response, level if excitation is None else excitation[0],
                                                    space, data, ctx, training and final)
                return energy, response, level, excitation, observed

            def relaxed(skipped):
                """The moments and the energy of the state of every frame that skips these levels."""
                if exchange is None:
                    return None, solved(None, skipped)[0].detach()
                return self.relaxed_moments(lambda field: solved(field, skipped)[0], coupling, moments, total, data,
                                            training, relax_moments)
            coupling = alone = moments = field = None
            index, skipped = data.get('excited_state'), data.get('skipped_levels')
            if exchange is not None:
                coupling = exchange(space.unpack(chemical), data['node_attrs'], ctx.lengths, data['edge_index'],
                                    None if self.hubbard is None else data['hubbard_u'])
                alone = self.response.alone(chemical, vector, space.attrs, space.present,
                                            space.pack(coupling.own*coupling.mean_moments))
                moments = data['initial_magmoms'].reshape(len(positions), -1).to(space.volume)
            if skipped is not None:
                # a candidate of higher_states
                return dict(zip(('relaxed_moments', 'energy'), relaxed(skipped)))
            if index is not None and bool((index > 1.).any()):
                skipped, moments = self.higher_states(
                    data, features, index.reshape(-1).long(), training=training, relax_moments=relax_moments,
                    insulating_atom_charge_constraint=insulating_atom_charge_constraint,
                    insulating_level_range=insulating_level_range)
            elif exchange is not None:
                moments, _ = relaxed(None)
            if exchange is not None:
                field = coupling.field(moments.requires_grad_(True))
            energy, response, level, excitation, observed = solved(field, skipped, True)
            atoms = node_energy if exchange is None else node_energy+coupling.energy(moments)
            energy = energy+scatter_sum(atoms, batch, dim=0, dim_size=len(space.counts))
            inputs = {'charge': charge, 'counter': counter, 'positions': positions if compute_force else None,
                      'electrons': electrons, 'moments': moments, 'field': field}
            inputs = {name: value for name, value in inputs.items() if value is not None}
            gradients = dict(zip(inputs, torch.autograd.grad(energy.sum(), list(inputs.values()), create_graph=training,
                                                             allow_unused=True)))
        forces = None
        if compute_force:
            forces = -gradients['positions'] if gradients['positions'] is not None else torch.zeros_like(positions)
        fermi_level = -gradients['charge']
        # dE/dQ along Q_cc = -Q, the voltage between the electrode and the counter charge
        cell_voltage = -fermi_level-(gradients['counter'] if gradients['counter'] is not None
                                     else torch.zeros_like(fermi_level))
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
        if electrons is not None:
            # dE/dX, the quasi-Fermi level of the conduction states above that of the valence states; fermi_level,
            # -dE/dQ at fixed X, lies between them
            output['quasi_fermi_level_splitting'] = gradients['electrons']
        # the states are read at the potential of each atom minus the Fermi level, held, and the bands of an excited
        # state, those of its ground state, at its ground level
        bias, _, coefficients, _, _, band_offset, opening, splitting, background = response
        origin = self.response.origin(bias.detach(), band_offset)
        ground = aligned = level.detach()+origin
        if excitation is not None:
            spins = excitation[2]
            excitation = excitation[0].detach()+origin, excitation[1].detach()
            ground = excitation[0]
        if exchange is not None:
            # the moments of the split bands, and the forces on those that split them
            found, collinear = -2.*gradients['field'], moments.shape[1] == 1
            if total is not None:
                # with a fixed total moment the electrons of either spin give the moments, which add up to it
                axis = 1. if collinear else field/splitting_of(field)[:, None]
                found = torch.where(total.isnan()[batch][:, None], found, space.unpack(spins)[:, None]*axis)
            values = {
                'magnetic_moments': found,
                'relaxed_moments': moments.detach(),
                'magnetic_moment': scatter_sum(found, batch, dim=0, dim_size=len(space.counts)),
                'fourier_magnetization_density': space.ngrid*torch.stack(
                    [point_modes(space.pack(part), space) for part in found.unbind(-1)], -1),
                'magnetic_forces': -gradients['moments']}
            output.update({name: value.squeeze(-1) if collinear else value for name, value in values.items()})
            if exchange_constants:
                output['exchange_constants'] = coupling.constants()
        if getattr(self, 'hubbard', None) is not None:
            output['hubbard_u'] = data['hubbard_u']
        if splitting is not None:
            moments = self.response.moments(coefficients, aligned, opening, background, splitting, thermal,
                                            excitation)*space.present
            output.update(magnetic_moments=space.unpack(moments), magnetic_moment=moments.sum(-1),
                          fourier_magnetization_density=point_modes(moments, space)*space.ngrid)
        labelled = data.get('band_gap_weight')
        labelled = labelled is not None and bool((labelled > 0).any())
        spectrum = data.get('dos')
        spectrum = spectrum is not None and spectrum.numel() > 0
        if return_band_properties or labelled or spectrum:
            count = ((self.band_edge_density or BAND_EDGE_DENSITY)*space.volume).clamp_max(BAND_EDGE_ELECTRONS)
            if return_band_properties or not training:
                below, above = self.response.band_gap(coefficients, ground, opening, space.present, count, splitting)
                # the band edges of an excited state have no Fermi level of its ground state to lie at
                edges = fermi_level if electrons is None else fermi_level.masked_fill(electrons != 0., float('nan'))
                output.update(valence_band_maximum=edges-below, conduction_band_minimum=edges+above,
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
                placed = ground+apart[:, None]*space.present
            if labelled:
                output['band_gap_parts'] = torch.stack(self.response.band_gap(coefficients, placed, opening,
                                                                              space.present, count, splitting), -1)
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
            curves = self.response.electrons(coefficients, ground, opening, background, steps, splitting)
            output.update(atomic_electrons=space.unpack(curves), dos_energies=energies,
                          cell_electrons=(curves*space.present[..., None]).sum(1))
        if training and getattr(self, 'replay', None) is not None:
            output['replay'] = self.replay.loss(self.replay_head)
        return output

    def observe(self, space, state, positions, charge, wide=None, outputs=True):
        """Electrostatic energy of a state, and with outputs its multipoles, dipole, vacuum potential and raw Fourier
        density and potential. With wide, the charges of the conduction states of an excited state, Gaussians of their
        own widths (FourierSpace.conduction_states)."""
        sigma, count = self.density_width, space.num_moments
        moments = state[..., :count]*state.new_tensor([sigma**l for l in component_orders(space.max_l)])
        density, regular = (space.expand(x) for x in coefficient_contributions(state, space))
        total_charge = state[..., 0].sum(-1)
        if wide is not None:
            # they count in the charges of their atoms
            density = density+space.expand(conduction_density(wide, space))
            total_charge = total_charge+wide.sum(-1)
            moments = moments+F.pad(wide[..., None], (0, count-1, 0, space.size-wide.shape[1]))
        # the mean density of a periodic cell, outside its selected modes
        mean = ((space.k2 == 0) & ~space.absolute[:, None])*(total_charge/space.volume)[:, None]
        coarse = density+torch.stack((mean, torch.zeros_like(space.k2)), -1)
        carrier = -space.coulomb[..., None]*coarse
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
        if not outputs:
            return electrostatic, None
        smooth = torch.where(space.mask, torch.exp(-.5*sigma**2*space.k2), 1.)
        boundary = space.field-space.slab_factor*(normal_dipole+space.counter_moment)
        potential = (torch.view_as_complex((carrier+regular).contiguous())/smooth-space.coulomb*space.counter_density
                     + space.ramp(boundary, width=0.))
        return electrostatic, {
            'density_coefficients': space.unpack(upstream_basis(moments, space.max_l)),
            'dipole': dipole,
            'vacuum_potential': space.vacuum_level(state, self.response.num_sources, wide),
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


def states_range(dataset):
    """How far (eV) the states of every atom reach to either side: ENERGY_ROOM beyond the farthest state that the
    labels of the training frames hold from the Fermi level, by their density of states or half their band gap (HOMO
    and LUMO of a molecule), and ENERGY_RANGE without such labels."""
    reach = 0.
    for data in dataset:
        shape = getattr(data, 'dos_shape', None)
        if shape is not None and int(shape.reshape(-1)[0]) > 0:
            reach = max(reach, float(data.dos_energy.abs().max()))
        if float(data.band_gap_weight) > 0.:
            reach = max(reach, .5*float(data.band_gap))
    return reach+ENERGY_ROOM if reach > 0. else ENERGY_RANGE


def band_edge_readings(dataset, width):
    """For every gapped frame with a density of states label: its volume, its band gap, and the holes and electrons
    of its smoothed label states up to each distance from the Fermi level."""
    frames = []
    for data in dataset:
        shape = getattr(data, 'dos_shape', None)
        gap = float(data.band_gap)
        if shape is None or int(shape[0]) == 0 or float(data.band_gap_weight) <= 0. or gap <= 0.:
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
    without them to the Fermi level and vacuum potential labels. Like the energy zeros, these constants are least-squares
    fits to the labels of the training frames, made whether or not a stage trains the labels, and they stay fixed in the
    training, so that a model trained on energies and forces alone reads its levels in the gauge of its DFT data.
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
    fermi, vacuum = [], []
    for data in dataset:
        # a molecule or a wire has the potential of the vacuum as its zero, no potential integrals of its atoms
        slab_or_bulk = float(data.pbc.reshape(-1).sum() >= 2)
        volume = abs(float(torch.linalg.det(data.cell.reshape(3, 3).double())))
        density = (slab_or_bulk*data.node_attrs.sum(0).double()/volume).tolist()
        if float(data.fermi_level_weight) > 0.:
            fermi.append((density, float(data.fermi_level)))
        if float(data.vacuum_potential_weight) > 0.:
            vacuum.append((density, float(data.vacuum_potential)))
    # an offset set by hand is kept
    offset = float(model.fermi_level_offset)
    computed = abs(offset-np.mean([label for _, label in fermi])) < 1.e-6 if fermi else offset == 0.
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
            model.vacuum_reference_integrals.copy_(torch.as_tensor(solution[1:]))
            if computed:
                model.fermi_level_offset.fill_(float(solution[0]))
            logging.info(f'No proto potentials: potential integrals of the neutral atoms of '
                         f'{model.atomic_numbers.tolist()} fitted to {len(fermi)} Fermi level and {len(vacuum)} vacuum '
                         f'potential labels, {[round(float(x), 2) for x in solution[1:]]} V A^3, Fermi level offset '
                         f'{float(model.fermi_level_offset):.4f} V; they stay fixed in the training')
    if model.band_edge_density is None:
        # the count with which the states of DFT return its band gaps most closely
        frames = band_edge_readings(train_loader.dataset, model.response.dos_width)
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
            logging.info(f"Band edge count {model.band_edge_density:.2e} electrons per A^3, the default: no gapped "
                         f"training frame has a density of states label that holds both its band edges")
    if model.exchange is not None:
        logging.info(f'The densities of states of {model.atomic_numbers.tolist()} start from '
                     f'{starting_states(model, dataset)} labels')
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
