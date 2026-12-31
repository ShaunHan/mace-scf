"""The Hubbard U of DFT+U, an input of every atom."""
from copy import deepcopy

import torch
from ase.data import covalent_radii
from torch import nn

# the ligands whose compounds DFT+U treats with a U, oxygen and fluorine
LIGANDS = (8, 9)
# a ligand counts fully up to, and not at all from, these multiples of the sum of the covalent radii
BOND = 1.1, 1.4
# ligands at which the U of an atom starts to rise from zero, and at which it is whole
NEIGHBOURS = 1., 3.


def smooth_step(x):
    """0 up to x = 0 and 1 from x = 1 on, with two continuous derivatives."""
    x = x.clamp(0., 1.)
    return x**3*(10.-15.*x+6.*x**2)


class HubbardU(nn.Module):
    """U_i = U - J (eV) of every atom, zero without +U. It is a parameter of the Hamiltonian of DFT+U, as the nuclear
    charge of the atom is, and enters where that does: the features of an atom start from its element and its U_i, and
    its local energy is that of DFT without U, that of DFT+U with the U of its element, and in between, as the energy
    of DFT+U is linear in U, their mean by its share of that U:

        E_i = E_i(DFT) + U_i/U (E_i(DFT+U) - E_i(DFT)).

    Both are read from the same features, that of DFT+U by the energy readouts of the model and that of DFT by readouts
    of its own. They start equal, or from the two functionals of a foundation model with several heads
    (foundation_head, foundation_head_without_u). The energies of DFT and DFT+U count from different zeros, so that
    every element has one zero per eV of its U beside its E0.

    A training frame has the U of its calculation. A simulation that turns a metal into its oxide needs U_i(R), DFT+U(R)
    of Kulik and Marzari (J. Chem. Phys. 135, 194105 (2011)): where hubbard_u is NaN, the U of an atom follows its
    neighbours. An atom with at most one oxygen or fluorine neighbour is one of a metal, without U, one with three or
    more has the U of its element in an oxide, and U_i rises smoothly between them. The energy is then a smooth
    function of the positions alone, and the forces, its derivative, hold that of U_i."""

    def __init__(self, atomic_numbers, num_channels, readouts):
        super().__init__()
        num_elements = len(atomic_numbers)
        # the energy readouts of an atom without U
        self.readouts = deepcopy(readouts)
        self.embedding = nn.Parameter(torch.zeros(num_elements, num_channels))
        # of every element: its energy zero per eV of U, and its U in an oxide, the largest of the training data
        self.register_buffer('zeros', torch.zeros(num_elements))
        self.register_buffer('values', torch.zeros(num_elements))
        self.register_buffer('radii', torch.tensor([float(covalent_radii[z]) for z in atomic_numbers]))
        self.register_buffer('ligands', torch.tensor([float(z in LIGANDS) for z in atomic_numbers]))

    def forward(self, lengths, data):
        """U of every atom: the given one, or where it is NaN the one that follows its neighbours."""
        given = data['hubbard_u']
        free = given.isnan()
        if not free.any():
            return given
        sender, receiver = data['edge_index']
        radii, ligands = data['node_attrs']@self.radii, data['node_attrs']@self.ligands
        length = lengths.reshape(-1)/(radii[sender]+radii[receiver])
        bonds = ligands[sender]*(1.-smooth_step((length-BOND[0])/(BOND[1]-BOND[0])))
        neighbours = torch.zeros_like(given).index_add(0, receiver, bonds)
        rise = smooth_step((neighbours-NEIGHBOURS[0])/(NEIGHBOURS[1]-NEIGHBOURS[0]))
        return torch.where(free, data['node_attrs']@self.values*rise, given)

    def features(self, data):
        """What the U of every atom adds to the features of its element."""
        return data['hubbard_u'][:, None]*(data['node_attrs']@self.embedding)

    def share(self, data):
        """What every atom has of the U of its element, one for the elements that never have a U."""
        values = data['node_attrs']@self.values
        return torch.where(values > 0., data['hubbard_u']/values.clamp(min=1.e-3), 1.)

    def energies(self, data):
        """Energy zero of the U of every atom."""
        return data['hubbard_u']*(data['node_attrs']@self.zeros)
