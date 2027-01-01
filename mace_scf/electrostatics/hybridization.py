import itertools
import math

import numpy as np
import torch
from ase.data import covalent_radii
from mace.modules.radial import BesselBasis, PolynomialCutoff
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch import nn
from torch.autograd.function import once_differentiable

from .sparse_spectrum import (DIAGONALIZATION_COST, FRONT_NUMBERS, POLE_TOLERANCE, SPARSE_ORBITALS, Elimination,
                              pole_expansion, pole_sum)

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

    def hamiltonians(self, levels, place, sizes, block, occupied, space, edge_index, unit_shifts, grid):
        """Matrices of the orbitals of every frame at its wave vectors, the levels (frames, orbitals) and the Bloch sums
        of the hoppings, as pairs of the wave vectors (indices into grid) and their matrices (wave vectors, orbitals,
        orbitals) over the orbitals of their frame: one pair for every size of frame, real at the Gamma point and the
        zone boundary and complex elsewhere. place (atoms, orbitals) numbers the orbitals of a frame, sizes counts
        them."""
        sender, receiver = edge_index
        device = block.device
        bond, a, b = (occupied[sender][:, :, None] & occupied[receiver][:, None, :]).nonzero().unbind(-1)
        rows, cols, values = place[sender[bond], a], place[receiver[bond], b], block[bond, a, b]
        frames, steps, counts, _, real = grid
        # every hopping with every wave vector of its frame
        frame = space.batch[sender[bond]]
        per_frame = torch.bincount(frames, minlength=len(space.counts))
        repeats = per_frame[frame]
        hop = torch.repeat_interleave(torch.arange(len(bond), device=device), repeats)
        start = torch.repeat_interleave(torch.cumsum(repeats, 0)-repeats, repeats)
        wave = (torch.cumsum(per_frame, 0)-per_frame)[frame[hop]]+torch.arange(len(hop), device=device)-start
        # turns of the phase exp(2 pi i k.m) of a hopping to the image of its receiver in the cell m, in units of
        # 1/prod(n)
        total = counts.prod(-1)[wave]
        turns = (steps[wave]*unit_shifts.round().long()[bond][hop]*(total[:, None]//counts[wave])).sum(-1) % total
        sizes = sizes[frames]
        groups = []
        for kind, size in sorted({(bool(r), int(s)) for r, s in zip(real.tolist(), sizes.tolist())}, reverse=True):
            which = torch.nonzero((real == kind) & (sizes == size)).squeeze(-1)
            position = torch.zeros_like(sizes)
            position[which] = torch.arange(len(which), device=device)
            pick = (real[wave] == kind) & (sizes[wave] == size)
            e, w, n, turn = hop[pick], wave[pick], total[pick], turns[pick]
            if kind:
                # the Gamma point and the zone boundary: phases +1 and -1, exact
                value = values[e]*(1-2*(2*turn//n)).to(values.dtype)
            else:
                angle = 2.*math.pi*turn.to(values.dtype)/n.to(values.dtype)
                value = values[e]*torch.polar(torch.ones_like(angle), angle)
            matrix = value.new_zeros(len(which)*size*size).index_add(
                0, position[w]*size*size+rows[e]*size+cols[e], value).view(len(which), size, size)
            groups.append((which, matrix+torch.diag_embed(levels[frames[which], :size].to(matrix.dtype))))
        return groups

    def spectral_sums(self, level, atom, block, occupied, space, edge_index, unit_shifts, grid, rounding, training):
        """sum_k w_k sum_i near_energy(lambda_ik) of every frame over its wave vectors k and the eigenvalues of its
        matrices, as the loop over hamiltonians gives it, without a matrix of all orbitals of a frame (solver
        'sparse'). The matrix of a frame is a block for every set of atoms that bonds join, since the hoppings are
        those of bonds: the molecules of a liquid, a slab with what is bound to it. Every set is taken on its own. The
        small ones are diagonalized together, those of one size at once. A set of many orbitals is summed over the
        poles of sparse_spectrum, where the fronts of its dissection cost less than its diagonalization: a chain, a
        sheet, a slab or a solid of many atoms. level are the levels of the orbitals, atom their atoms."""
        sender, receiver = edge_index
        device, frames_count = block.device, len(space.counts)
        graph = coo_matrix((np.ones(len(sender)), (sender.cpu().numpy(), receiver.cpu().numpy())),
                           shape=(len(occupied),)*2)
        count, labels = connected_components(graph, directed=False)
        labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        # the set of every orbital and its place among the orbitals of its set, which are ordered by their atoms
        own = labels[atom]
        sizes = torch.bincount(own, minlength=count)
        ordering = torch.argsort(own, stable=True)
        place = torch.empty_like(ordering)
        place[ordering] = torch.arange(len(own), device=device)-(torch.cumsum(sizes, 0)-sizes)[own[ordering]]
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
        per_frame = torch.bincount(frames, minlength=frames_count)
        waves = per_frame[home]
        first = torch.cumsum(waves, 0)-waves
        each = torch.repeat_interleave(torch.arange(count, device=device), waves)
        vector = (torch.cumsum(per_frame, 0)-per_frame)[home][each]+torch.arange(len(each), device=device)-first[each]
        # every entry with every wave vector of its set, and the turns of its phase (hamiltonians)
        repeats = waves[group]
        hop = torch.repeat_interleave(torch.arange(len(values), device=device), repeats)
        matrix = first[group[hop]]+torch.arange(len(hop), device=device)-torch.repeat_interleave(
            torch.cumsum(repeats, 0)-repeats, repeats)
        wave = vector[matrix]
        total = counts.prod(-1)[wave]
        turns = (steps[wave]*shifts[hop]*(total[:, None]//counts[wave])).sum(-1) % total
        energy = values.new_zeros(frames_count)
        # the sets of many orbitals whose dissection costs less than their diagonalization: summed over poles
        dissected = torch.zeros(count, dtype=torch.bool, device=device)
        tolerance = getattr(self, 'pole_tolerance', POLE_TOLERANCE)
        for chosen in torch.nonzero(sizes >= getattr(self, 'sparse_orbitals', SPARSE_ORBITALS)).flatten().tolist():
            mine = group == chosen
            atoms = torch.unique_consecutive(atom[own == chosen], return_inverse=True)[1]
            elimination = Elimination(rows[mine].cpu().numpy(), columns[mine].cpu().numpy(), atoms.cpu().numpy())
            pick = group[hop] == chosen
            entries, plain = values[mine], bool(real[vector[first[chosen]:first[chosen]+waves[chosen]]].all())
            turn, n = turns[pick].view(len(entries), -1).T, total[pick].view(len(entries), -1).T
            if plain:
                entries = entries*(1-2*(2*turn//n)).to(entries.dtype)
            else:
                angle = 2.*math.pi*turn.to(entries.dtype)/n.to(entries.dtype)
                entries = entries*torch.polar(torch.ones_like(angle), angle)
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
            which = vector[first[chosen]:first[chosen]+waves[chosen]]
            energy = energy.index_add(0, frames[which], weights[which]*sums)
        # the other sets: the matrices of one size are diagonalized at once
        kinds, orbitals, open_sets = real[vector], sizes[each], ~dissected[each]
        for kind, size in sorted({(bool(r), int(s)) for r, s in zip(kinds[open_sets].tolist(),
                                                                    orbitals[open_sets].tolist())}, reverse=True):
            which = torch.nonzero((kinds == kind) & (orbitals == size) & open_sets).squeeze(-1)
            position = torch.zeros_like(each)
            position[which] = torch.arange(len(which), device=device)
            pick = (kinds[matrix] == kind) & (orbitals[matrix] == size) & open_sets[matrix]
            e, m, n, turn = hop[pick], matrix[pick], total[pick], turns[pick]
            if kind:
                value = values[e]*(1-2*(2*turn//n)).to(values.dtype)
            else:
                angle = 2.*math.pi*turn.to(values.dtype)/n.to(values.dtype)
                value = values[e]*torch.polar(torch.ones_like(angle), angle)
            dense = value.new_zeros(len(which)*size*size).index_add(
                0, position[m]*size*size+rows[e]*size+columns[e], value).view(len(which), size, size)
            energy = energy.index_add(0, frames[vector[which]],
                                      weights[vector[which]]*_SpectralSum.apply(dense, rounding))
        return energy

    def forward(self, chemical, attrs, space, edge_index, vectors, lengths, unit_shifts, band, places, width,
                training=False, solver='dense'):
        """band (frames, atoms, states) are the electrons of the band states of every atom, places their depths below
        the Fermi level (eV), each state a Gaussian step of half width width; unit_shifts are the cells of the
        receivers of the edges; training marks a training step. solver is 'dense', one diagonalization of all orbitals
        of a frame for each wave vector, or 'sparse', the same sum from the sets of bonded atoms (spectral_sums)."""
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
        # orbitals of every frame, and the place of every orbital among those of its frame
        frame, frames = space.batch[atom], len(space.counts)
        sizes = torch.bincount(frame, minlength=frames)
        place = (torch.cumsum(occupied.flatten(), 0)-1).view_as(occupied)-(torch.cumsum(sizes, 0)-sizes)[
            space.batch][:, None]
        levels = level.new_zeros(frames, int(sizes.max())).index_put((frame, place[atom, orbital]), level)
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
        if solver == 'sparse':
            energy = energy+self.spectral_sums(level, atom, block, occupied, space, edge_index, unit_shifts, grid,
                                               rounding, training)
            return 2.*self.strength*energy
        if solver != 'dense':
            raise ValueError(f'The solver of the orbital term is dense or sparse, not {solver}')
        for which, matrix in self.hamiltonians(levels, place, sizes, block, occupied, space, edge_index, unit_shifts,
                                               grid):
            energy = energy.index_add(0, grid[0][which], grid[3][which]*_SpectralSum.apply(matrix, rounding))
        # both spins
        return 2.*self.strength*energy
