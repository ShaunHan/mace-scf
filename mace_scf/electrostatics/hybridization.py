import itertools
import math

import numpy as np
import torch
from mace.modules.radial import BesselBasis, PolynomialCutoff
from torch import nn
from torch.autograd.function import once_differentiable

# Gauss-Legendre nodes of the integral over imaginary energies
NODES = 16
# width (A) of the crystal that the Bloch phases of a periodic cell sample along each of its periodic directions
BLOCH_LENGTH = 16.


def imaginary_energies(scale):
    """Squares of the imaginary energies w = scale u/(1-u) at the Gauss-Legendre nodes u of (0, 1), and the weights c
    of the energy of a state at x, q(x) = -sum c ln(w^2 + x^2)."""
    nodes, weights = np.polynomial.legendre.leggauss(NODES)
    u, weights = (nodes+1.)/2., weights/2.
    return (scale*u/(1.-u))**2, scale*weights/(1.-u)**2/(2.*math.pi)


class _SpectralGradient(torch.autograd.Function):
    """V q'(lambda) V^H, the derivative of sum_i q(lambda_i) by the Hermitian matrix with eigenvalues lambda and
    eigenvectors V; its own derivative by the Daleckii-Krein formula, with the divided differences of q' in closed
    form, smooth through degenerate eigenvalues."""

    @staticmethod
    def forward(ctx, hamiltonian, values, vectors, squares, weights):
        ctx.save_for_backward(values, vectors, squares, weights)
        slope = -(weights*2.*values[..., None]/(squares+values[..., None]**2)).sum(-1)
        return (vectors*slope[..., None, :].to(vectors.dtype))@vectors.mH

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        values, vectors, squares, weights = ctx.saved_tensors
        # (q'(a) - q'(b))/(a - b) = -sum c 2 (w^2 - a b)/((w^2 + a^2)(w^2 + b^2))
        p = 1./(squares+values[..., None]**2)
        curvature = -2.*(((p*weights*squares)@p.mT)-((values[..., None]*p*weights)@(values[..., None]*p).mT))
        rotated = vectors.mH@((grad+grad.mH)/2.)@vectors
        return vectors@(curvature.to(vectors.dtype)*rotated)@vectors.mH, None, None, None, None


class _SpectralSum(torch.autograd.Function):
    """sum_i q(lambda_i) over the eigenvalues lambda of Hermitian matrices."""

    @staticmethod
    def forward(ctx, hamiltonian, squares, weights):
        values, vectors = torch.linalg.eigh(hamiltonian)
        ctx.save_for_backward(hamiltonian, values, vectors, squares, weights)
        return -(weights*torch.log(squares+values[..., None]**2)).sum((-2, -1))

    @staticmethod
    def backward(ctx, grad):
        hamiltonian, values, vectors, squares, weights = ctx.saved_tensors
        gradient = _SpectralGradient.apply(hamiltonian, values, vectors, squares, weights)
        return grad[..., None, None].to(gradient.dtype)*gradient, None, None


def hybridization_energy(levels, couplings, scale):
    """Change of the grand potential at the Fermi level when orbitals hybridize at zero temperature (Lloyd's formula),
    for one spin:

        dOmega = (1/pi) Im int_{-inf}^0 ln det(1 - g(E) V) dE = -(1/pi) int_0^inf ln|det(1 - g(i w) V)| dw,

    with g = 1/(z - levels) the orbitals alone. levels (matrices, orbitals) are their energies from the Fermi level;
    couplings (matrices, orbitals, orbitals) are the hoppings V between them, Hermitian, real or complex. With the
    eigenvalues lambda of H = levels + V, ln|det(1 - g V)| = sum_i (ln(w^2 + lambda_i^2) - ln(w^2 + levels_i^2))/2, so
    that the integral over the imaginary energies w = scale u/(1-u), at the Gauss-Legendre nodes u of (0, 1), is
    dOmega = sum_i q(lambda_i) - sum_i q(levels_i), q(x) = -sum c ln(w^2 + x^2). No node is zero, so that the energy
    stays smooth where a level of the hybridized orbitals crosses the Fermi level. One eigendecomposition per matrix
    gives the energy, its gradient (q' of H) and the derivative of that (Daleckii-Krein), in closed form."""
    squares, weights = imaginary_energies(scale)
    squares, weights = levels.new_tensor(squares), levels.new_tensor(weights)
    hamiltonian = couplings+torch.diag_embed(levels.to(couplings.dtype))
    alone = -(weights*torch.log(squares+levels[..., None]**2)).sum((-2, -1))
    return _SpectralSum.apply(hamiltonian, squares, weights)-alone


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
    """Energy that the orbitals of the atoms gain when bonded atoms share their electrons.

    Every atom has s and p orbitals (s alone for a response of charges alone; hydrogen and helium start without p), each
    one state per spin, as full as the atom fills the band states of both spins (not its background), so that both spins
    hybridize alike: the state lies where a Fermi function as wide as the states of the density of states fills it as
    far, at the Fermi level for a half-filled atom, far below it for a filled one and far above it for an empty one,
    shifted for each shell by a readout of the features of the response. The orbitals of two atoms closer than the
    cutoff couple by Slater-Koster hoppings, ss sigma, sp sigma, pp sigma and pp pi: radial functions of the distance
    times the amplitude of the orbital of either atom. hybridization_energy sums every path of the electrons through the
    bonds of a frame: half-filled orbitals near the Fermi level carry the energy of a bond far along a conjugated chain
    or through a metal, filled and empty orbitals keep it near. A periodic cell stands for its infinite crystal: a bond
    to an image in the cell m carries the Bloch phase exp(2 pi i k.m), and the energy is the mean over the wave vectors
    k of bloch_grid, which samples a crystal at least bloch_length wide, so that a path that winds around the cell is
    not taken for one that closes in the crystal. The energy enters with a learned strength that starts at zero: a model
    starts from its backbone, a finetune from its foundation model, and the energy of the shared orbitals, and with it
    their pull on the density of states, grows only as far as the data ask for it.
    """

    def __init__(self, r_max, atomic_numbers, width, max_l=1, num_basis=8, num_cutoff_basis=5,
                 bloch_length=BLOCH_LENGTH):
        super().__init__()
        self.shells = 2 if max_l >= 1 else 1
        self.orbitals = 4 if max_l >= 1 else 1
        self.bloch_length = float(bloch_length)
        self.bessel = BesselBasis(r_max, num_basis)
        self.cutoff = PolynomialCutoff(r_max, num_cutoff_basis)
        # ss sigma, sp sigma, pp sigma, pp pi; hoppings start at about 0.1 eV, a perturbation of the orbitals that already
        # reaches along a conjugated chain
        self.hopping = nn.Linear(num_basis, 4 if max_l >= 1 else 1, bias=False)
        nn.init.normal_(self.hopping.weight, std=.1)
        valence = [[1.]+[float(z > 2)]*(self.shells-1) for z in atomic_numbers]
        self.species_amplitude = nn.Parameter(torch.tensor(valence, dtype=torch.get_default_dtype()))
        self.amplitude_readout = nn.Linear(width, self.shells)
        self.level_readout = nn.Linear(width, self.shells)
        self.strength = nn.Parameter(torch.zeros(()))
        for readout in (self.amplitude_readout, self.level_readout):
            nn.init.zeros_(readout.weight)
            nn.init.zeros_(readout.bias)
        self.register_buffer('shell_of_orbital', torch.tensor([0, 1, 1, 1][:self.orbitals]))

    def couplings(self, chemical, attrs, space, edge_index, vectors, lengths, unit_shifts, grid):
        """Bloch sums of the hoppings between the orbitals of every frame at its wave vectors, as pairs of the wave
        vectors (indices into grid) and their matrices (wave vectors, orbitals, orbitals) over the orbitals of the atoms
        of their frame: one pair for every size of frame, real at the Gamma point and the zone boundary and complex
        elsewhere."""
        amplitude = space.unpack(attrs@self.species_amplitude+self.amplitude_readout(chemical))
        sender, receiver = edge_index
        first, second = amplitude[sender], amplitude[receiver]
        t = self.hopping(self.bessel(lengths)*self.cutoff(lengths))
        if self.orbitals == 1:
            block = (t[:, 0]*first[:, 0]*second[:, 0])[:, None, None]
        else:
            u = vectors/lengths
            ss = t[:, 0]*first[:, 0]*second[:, 0]
            sp = (t[:, 1]*first[:, 0]*second[:, 1])[:, None]*u
            ps = -(t[:, 1]*first[:, 1]*second[:, 0])[:, None]*u
            pp = (first[:, 1]*second[:, 1])[:, None, None]*(
                t[:, 3, None, None]*torch.eye(3, dtype=u.dtype, device=u.device)
                + (t[:, 2]-t[:, 3])[:, None, None]*u[:, :, None]*u[:, None, :])
            block = torch.cat((torch.cat((ss[:, None, None], sp[:, None, :]), -1),
                               torch.cat((ps[:, :, None], pp), -1)), 1)
        o = self.orbitals
        orbital = torch.arange(o, device=lengths.device)
        rows = (space.slot[sender]*o)[:, None]+orbital
        cols = (space.slot[receiver]*o)[:, None]+orbital
        frames, steps, counts, _, real = grid
        # every edge with every wave vector of its frame
        edge_frame = space.batch[sender]
        per_frame = torch.bincount(frames, minlength=len(space.counts))
        repeats = per_frame[edge_frame]
        edge = torch.repeat_interleave(torch.arange(len(sender), device=lengths.device), repeats)
        start = torch.repeat_interleave(torch.cumsum(repeats, 0)-repeats, repeats)
        wave = (torch.cumsum(per_frame, 0)-per_frame)[edge_frame[edge]]+torch.arange(
            len(edge), device=lengths.device)-start
        # turns of the phase exp(2 pi i k.m) of an edge to the image of its receiver in the cell m, in units of 1/prod(n)
        total = counts.prod(-1)[wave]
        turns = (steps[wave]*unit_shifts.round().long()[edge]*(total[:, None]//counts[wave])).sum(-1) % total
        # the matrices of a frame span the orbitals of its own atoms
        sizes = torch.tensor(space.counts, device=lengths.device)[frames]*o
        groups = []
        for kind, size in sorted({(bool(r), int(s)) for r, s in zip(real.tolist(), sizes.tolist())}, reverse=True):
            which = torch.nonzero((real == kind) & (sizes == size)).squeeze(-1)
            position = torch.zeros_like(sizes)
            position[which] = torch.arange(len(which), device=lengths.device)
            pick = (real[wave] == kind) & (sizes[wave] == size)
            e, w, n, turn = edge[pick], wave[pick], total[pick], turns[pick]
            if kind:
                # the Gamma point and the zone boundary: phases +1 and -1, exact
                value = block[e]*(1-2*(2*turn//n)).to(block.dtype)[:, None, None]
            else:
                angle = 2.*math.pi*turn.to(block.dtype)/n.to(block.dtype)
                value = block[e]*torch.polar(torch.ones_like(angle), angle)[:, None, None]
            flat = (position[w][:, None, None]*size*size+rows[e][:, :, None]*size+cols[e][:, None, :]).flatten()
            groups.append((which, value.new_zeros(len(which)*size*size).index_add(0, flat, value.flatten()).view(
                len(which), size, size)))
        return groups

    def forward(self, chemical, attrs, space, edge_index, vectors, lengths, unit_shifts, band, places, width, scale):
        """band (frames, atoms, states) are the electrons of the band states of every atom, places their depths below
        the Fermi level (eV), those of both spins side by side for spin-polarized data, each state a Gaussian step of
        half width width; unit_shifts are the cells of the receivers of the edges."""
        crossed = lengths.new_zeros(len(space.counts), 3).index_add(
            0, space.batch[edge_index[0]], (unit_shifts != 0).to(lengths.dtype)) > 0
        grid = bloch_grid(space.cell, crossed, self.bloch_length)
        groups = self.couplings(chemical, attrs, space, edge_index, vectors, lengths, unit_shifts, grid)
        frames, share = grid[0], grid[3]
        offsets = self.level_readout(chemical)[..., self.shell_of_orbital]
        weight = torch.log(torch.where(band > 0., band, 1.))
        # the level a Fermi function as wide as the states fills as far as the atom fills its band states of both
        # spins: both spins hybridize alike, and the spin splitting stays with the band states
        filling = width*(torch.logsumexp(weight+torch.special.log_ndtr(-2.**.5*places/width), -1)
                         - torch.logsumexp(weight+torch.special.log_ndtr(2.**.5*places/width), -1))
        levels = (filling[..., None]+offsets).flatten(-2)
        total = lengths.new_zeros(len(space.counts))
        for which, couplings in groups:
            total = total.index_add(0, frames[which], share[which]*hybridization_energy(
                levels[frames[which], :couplings.shape[-1]], couplings, scale))
        return 2.*self.strength*total
