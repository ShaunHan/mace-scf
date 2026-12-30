"""The excited states of solids and molecules: the pairs of an excited electron and the hole that it leaves."""
import torch
from torch import nn

# scalar states of a pair beyond the labelled ones, for a labelled state to meet: the next states have no labels
UNLABELLED = 2
# energy (eV) of an electron and a hole on one atom: the unit of the matrices, and the distance of the states of a pair
# at the start of a training
UNIT = 10.
# directions that every atom takes from its vector features
DIRECTIONS = 8
# distance (eV) below which the crossing of two states is rounded in the second derivatives, those of a training
CROSSING = 1.e-2


def eigenvalue(matrix, index):
    """The eigenvalue index (cells,) of symmetric matrices (cells, n, n), by perturbation theory to the second order in
    the matrix from its value: with exact derivatives, finite where states meet."""
    values, states = torch.linalg.eigh(matrix.detach())
    index = index[:, None]
    state = states.gather(2, index[:, None].expand(-1, matrix.shape[1], 1))
    elements = (states.mT@(matrix@state))[..., 0]
    gaps, others = values.gather(1, index)-values, elements.scatter(1, index, 0.)
    return elements.gather(1, index)[:, 0]+(gaps/(gaps.square()+CROSSING**2)*others.square()).sum(-1)


class Excitations(nn.Module):
    """The interaction of excited electrons with the holes that they leave, in a solid as in a molecule.

    The bands of the atoms hold the electrons and the holes. At the minimum (PotentialResponse.minimum) a frame with X
    excited electrons has c_i pairs on every atom, half of the electrons in its conduction states and of the holes in
    the others, X in all. Pairs that do not meet cost what the bands say: the energy of a few of them in a solid is its
    band gap, as in DFT. An electron and a hole on the same atom interact, in proportion to c_i^2 and in several ways,
    the states of the pair:

        E_n = min E + w_n,    w_n the n-th eigenvalue of sum_i c_i^2 A_i,

    A_i a small symmetric matrix that the atom reads from its features. So the band gaps and the interaction of
    electron-hole pairs give the excited states, as in linear-response TDDFT (Casida's equation): S1, S2, ... of a
    molecule are n = 1, 2, ... of X = 1, and T1, T2, ... those of pairs with parallel spins, a total moment of 2: the
    same minimum with matrices of their own, as the two differ by the exchange of the electron and the hole alone. A
    solid with X excited electrons is n = 1.

    As orbitals, pairs have a symmetry:

        A_i = [ S_i    V_i ]
              [ V_i^T  P_i ].

    S_i holds states that are scalars, P_i states with the three components of a vector, and V_i, made of vectors,
    couples them. In a planar molecule a pair of an orbital in the plane and a pi orbital changes its sign under the
    reflection in the plane, a pair of two pi orbitals does not. The two states pass through each other there, and out
    of the plane they mix in proportion to the displacement.

    The states keep their order. They are smooth in the positions where they lie apart, and two that meet form a cone,
    a conical intersection, as those of the reference do. The matrix has more states than the labels, so that the
    highest labelled one can meet the next. A frame without excited electrons has none."""

    def __init__(self, num_scalars, num_vectors, num_states, triplets=False, width=64):
        super().__init__()
        self.num_states, self.triplets = int(num_states), bool(triplets)
        # scalar and vector states, and what an atom reads for them: S_i, the levels of P_i, V_i, the directions of P_i
        n, p = self.num_states+UNLABELLED, self.num_states
        self.shapes = (n, n, 1), (p, p, 1), (p, n, DIRECTIONS), (p, p, DIRECTIONS)
        self.sizes = [a*b*c for a, b, c in self.shapes]
        self.directions = nn.Linear(num_vectors, DIRECTIONS, bias=False)
        self.readout = nn.Sequential(nn.Linear(num_scalars, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, (1+self.triplets)*sum(self.sizes)))
        nn.init.normal_(self.readout[-1].weight, std=1.e-3)
        levels = torch.arange(float(n+p-1))
        start = torch.diag(levels[:n]).flatten(), torch.diag(levels[n-1:]).flatten(), torch.zeros(sum(self.sizes[2:]))
        self.readout[-1].bias.data = torch.cat(start).repeat(1+self.triplets)

    def matrices(self, scalars, vectors):
        """A_i (eV) of every atom, (..., spins, states, states), from its scalar and vector features."""
        u = self.directions(vectors.mT).mT
        parts = self.readout(scalars).unflatten(-1, (-1, sum(self.sizes))).split(self.sizes, -1)
        s, level, v, q = (part.unflatten(-1, shape) for part, shape in zip(parts, self.shapes))
        v = torch.einsum('...spnk,...kx->...spxn', v, u).flatten(-3, -2)
        p = torch.einsum('...spqk,...kx,...ky->...spxqy', q, u/(1.+u.square().sum(-1, keepdim=True)), u)
        p = (p+torch.einsum('...spqk,xy->...spxqy', level, torch.eye(3).to(u))).flatten(-4, -3).flatten(-2)
        a = torch.cat((torch.cat((s[..., 0], v.mT), -1), torch.cat((v, p), -1)), -2)
        return .5*UNIT*(a+a.mT)

    def forward(self, matrices, pairs, number, triplet=None):
        """w_n of the state n = number (cells,) of every frame, from the matrices and the pairs (cells, atoms) of its
        atoms. triplet (cells,) marks the frames whose pairs have a total moment."""
        spin = torch.zeros_like(number) if triplet is None else triplet.long()
        # a frame without pairs has no states: their equal energies would have no derivatives
        rows = torch.nonzero(pairs.sum(-1) > 1.e-6)[:, 0]
        matrix = (pairs[rows].square()[..., None, None]*matrices[rows, :, spin[rows]]).sum(1)
        return pairs.new_zeros(len(pairs)).index_add(0, rows, eigenvalue(matrix, number[rows]-1))
