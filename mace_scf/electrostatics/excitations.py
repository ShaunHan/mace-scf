"""The excited states of a frame: how its excited electrons and the holes that they leave go together."""
import torch
from torch import nn

# states beyond the labelled ones, for a labelled state to meet: the next states of the reference have no labels
UNLABELLED = 2
# distance (eV) of the states at the start of a training
SPACING = 1.


class Excitations(nn.Module):
    """Energies of the states S1, S2, ... of a frame, or T1, T2, ..., above the minimum of its energy.

    The minimum with excited electrons, or with a fixed total moment (PotentialResponse.minimum), holds an electron and
    its hole in their mean field: it gives the charges of the frame and the c_i pairs of them on every atom. The states
    differ in how the electron and the hole go together. In linear-response TDDFT (Casida's equation) they are the
    eigenvectors of a matrix of electron-hole pairs and their energies its eigenvalues; here every atom has a small
    symmetric matrix A_i, read from its scalar features, and the state n of the frame lies at

        E_n = min E + w_n,    w_n the n-th eigenvalue of sum_i c_i A_i.

    The states keep their order. They are smooth in the positions where they lie apart, and two that meet form a cone,
    a conical intersection, as those of the reference do. The matrix has more states than the labels, so that the
    highest labelled one can meet the next. An atom counts by its share of the excitation: molecules far apart have
    the states of either one, and a frame without excited electrons has none. The pairs of a singlet and of a triplet,
    whose exchange differs, have matrices of their own."""

    def __init__(self, num_scalars, num_states, triplets=False, width=64):
        super().__init__()
        self.num_states, self.size = int(num_states), int(num_states)+UNLABELLED
        self.readout = nn.Sequential(nn.Linear(num_scalars, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, (1+triplets)*self.size**2))
        nn.init.normal_(self.readout[-1].weight, std=1.e-2)
        self.readout[-1].bias.data = torch.diag(SPACING*torch.arange(float(self.size))).flatten().repeat(1+triplets)
        # energy zero (eV) of a pair of a singlet and of a triplet, fitted as the E0s are
        self.register_buffer('zeros', torch.zeros(1+triplets))

    def counts(self, data):
        """Pairs (cells, spins) of an electron and a hole of every frame, of its singlets and of its triplets."""
        electrons, moment = (data[key].reshape(-1) for key in ('excited_electrons', 'total_magnetic_moment'))
        return torch.stack((electrons, .5*moment.nan_to_num().abs()), -1)[:, :len(self.zeros)]

    def matrices(self, scalars):
        """A_i of every atom (..., spins, states, states) from its scalar features."""
        a = self.readout(scalars).unflatten(-1, (len(self.zeros), self.size, self.size))
        return .5*(a+a.mT)

    def forward(self, matrices, pairs, number, moment=None):
        """w_n of the state n = number (cells,) of every frame, from the matrices and the pairs (cells, atoms) of its
        atoms. moment (cells,) is the total moment that it holds, that of a triplet, and NaN where it is free."""
        spin = torch.zeros_like(number) if moment is None else (~moment.isnan()).long()
        # a frame without pairs has no states: their equal energies would have no derivatives
        rows = torch.nonzero(pairs.sum(-1) > 1.e-6)[:, 0]
        matrix = (pairs[rows][..., None, None]*matrices[rows, :, spin[rows]]).sum(1)
        states = torch.linalg.eigvalsh(matrix).gather(1, number[rows][:, None]-1)[:, 0]
        return pairs.new_zeros(len(pairs)).index_add(0, rows, states)
