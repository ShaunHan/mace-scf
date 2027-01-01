"""The electronic states of a frame: the moments of its atoms and their exchange, its excited states, pairs of an
excited electron and the hole that it leaves, and the Hubbard U of DFT+U, an input of every atom."""
from copy import deepcopy

import numpy as np
import torch
from ase.data import covalent_radii
from e3nn import o3
from mace.modules.radial import BesselBasis, PolynomialCutoff
from scipy import sparse
from scipy.optimize import nnls
from torch import nn

from .atomic_response import DOS_START, AtomicResponse

# exchange constant (eV per squared Bohr magneton) that every atom starts from, Stoner's of the 3d metals; the learned
# ones lie between zero and twice as much
EXCHANGE_START = 1.
# orbitals of the shell that a Hubbard U acts on, d
ORBITALS = 5
# scalar states of a pair beyond the labelled ones, for a labelled state to meet: the next states have no labels
UNLABELLED = 2
# energy (eV) of an electron and a hole on one atom: the unit of the matrices, and the distance of the states of a pair
# at the start of a training
UNIT = 10.
# directions that every atom takes from its vector features
DIRECTIONS = 8
# distance (eV) below which the crossing of two states is rounded in the second derivatives, those of a training
CROSSING = 1.e-2
# the ligands whose compounds DFT+U treats with a U, oxygen and fluorine
LIGANDS = (8, 9)
# a ligand counts fully up to, and not at all from, these multiples of the sum of the covalent radii
BOND = 1.1, 1.4
# ligands at which the U of an atom starts to rise from zero, and at which it is whole
NEIGHBOURS = 1., 3.


class Exchange(nn.Module):
    """Exchange energy of the moments m_i (Bohr magnetons) of the atoms, and what their bands know of the other spins.

    The energy is -1/4 sum_ij m_i W_ij m_j. W_ii = I_i + U_i/5 holds the exchange constant I_i of an atom (Stoner's,
    Hund's rule), between 0 and 2 eV, and the share of its Hubbard U in it: U/2 sum_s tr(n_s - n_s^2) of DFT+U has the
    term -U m^2/20 for a d shell. W_ij = J_ij couples two atoms, parallel where it is positive, opposite where it is
    negative. The couplings of an atom together stay weaker than its own exchange,

        J_ij = sqrt(I_i I_j/(n_i n_j)) p_ij,    n_i = 1 + sum_j |p_ij|,

    so that W has no negative eigenvalue and the self-consistent moments are minima of the energy. The exchange field
    s = W m splits the bands of every atom (SpinResponse).

    The bands of an atom follow the fields around it in two ways. Electrons hop between the bands of the same spin,
    whose distance is that of the fields: v_i = sum_j t_ij (s_j - s_i) over the neighbours j vanishes where all fields
    are equal, as in an elemental ferromagnet, and is largest between opposite moments. And the size of a moment tells
    the valence of its atom, such as Fe2+ and Fe3+, by which it draws the electrons of its neighbours:
    e_i = sum_j w_ij f(|s_j|), beside f(|s_i|) of the atom itself. t_ij and w_ij have parts of s, p and d symmetry
    along the bond. The effect v^2/(1 + v^2) ends where the electrons no longer hop, so that the moments cannot drive
    the bands, and the bands the moments, without limit. For the same reason the splitting of the bands and f saturate
    beyond the largest moment of the element in the training data (largest_moments), where nothing is known. I, p, t
    and w are read from the features of the atoms, all but I with the distance.

    As the E0s of MACE count from isolated atoms, the energy of exchange counts from atoms with the mean moment of their
    element in the training data (mean_moments), alone in their own field: the local energy of the backbone is that of
    magnetic atoms, and the exchange adds what their state changes."""

    def __init__(self, r_max, num_elements, width, num_basis=8):
        super().__init__()
        self.bessel, self.cutoff = BesselBasis(float(r_max), num_basis), PolynomialCutoff(float(r_max), 6)
        self.shared = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.register_buffer('mean_moments', torch.zeros(num_elements))
        # Bohr magnetons, more than any atom has as long as no training frame has moments
        self.register_buffer('largest_moments', torch.full((num_elements,), 10.))
        self.species = nn.Parameter(torch.zeros(num_elements))
        self.atom_readout = nn.Linear(width, 1, bias=False)
        self.pair_readout = nn.Linear(width, num_basis, bias=False)
        self.hopping = nn.Linear(num_basis, 2*3*width, bias=False)
        self.hopping_readout = nn.Linear(5*width, width, bias=False)
        self.moment_embedding = nn.Parameter(torch.zeros(num_elements, num_basis, 2*width))
        for layer in (self.atom_readout, self.pair_readout, self.hopping_readout):
            nn.init.zeros_(layer.weight)

    def forward(self, chemical, attrs, vectors, lengths, edge_index, hubbard_u=None):
        """The exchange of a batch, from the features (atoms, width) and the U of the atoms."""
        hidden, (sender, receiver) = self.shared(chemical), edge_index
        stoner = 2.*EXCHANGE_START*torch.sigmoid(attrs@self.species+self.atom_readout(hidden)[:, 0])
        own = stoner if hubbard_u is None else stoner+hubbard_u/ORBITALS
        radial = self.bessel(lengths)*self.cutoff(lengths)
        pair = (self.pair_readout(hidden[sender]*hidden[receiver])*radial).sum(-1)
        # |p|, smooth where p changes its sign
        size = torch.ones_like(own).index_add(0, receiver, pair*torch.tanh(100.*pair))
        scale = torch.sqrt(stoner/size)
        harmonics = o3.spherical_harmonics([0, 1, 2], vectors, normalize=True, normalization='component')
        weights = self.hopping(radial).unflatten(-1, (2, 3, -1))*hidden[sender][:, None, None]
        weights = weights[:, :, [0]+3*[1]+5*[2]]*harmonics[:, None, :, None]
        return Coupling(own, scale[sender]*pair*scale[receiver], *weights.unbind(1), self.hopping_readout,
                        torch.einsum('az,zkc->akc', attrs, self.moment_embedding), edge_index,
                        attrs@self.mean_moments, attrs@self.largest_moments)


class Coupling:
    """Exchange of the atoms of a batch: own (atoms,) and pair (edges,) are W, hopping and weights (edges, components,
    channels) t and w, embedding (atoms, functions, 2 channels) f, of the atom itself and for its neighbours."""

    def __init__(self, own, pair, hopping, weights, readout, embedding, edge_index, mean_moments, largest_moments):
        self.own, self.pair, self.hopping, self.weights, self.readout = own, pair, hopping, weights, readout
        self.embedding, self.edge_index = embedding, edge_index
        self.mean_moments, self.largest_moments = mean_moments, largest_moments

    def field(self, moments):
        """The exchange field W m of the moments (atoms, components)."""
        sender, receiver = self.edge_index
        return (self.own[:, None]*moments).index_add(0, receiver, self.pair[:, None]*moments[sender])

    def splitting(self, field):
        """Splitting (atoms,) of the bands at the exchange field: the field, up to that of the largest moment of the
        element, and at most twice this one."""
        full = self.own*self.largest_moments
        share = splitting_of(field)/full
        within = share.clamp(-1., 1.)
        return full*(within+torch.tanh(share-within))

    def environment(self, field):
        """What the exchange field of an atom and those around it add to its features (atoms, width)."""
        sender, receiver = self.edge_index
        functions = functions_of(splitting_of(field)/(self.own*self.largest_moments), self.embedding.shape[1])
        own, sent = torch.einsum('ak,akc->ac', functions, self.embedding).chunk(2, -1)
        v = field.new_zeros(len(field), *self.hopping.shape[1:], field.shape[1]).index_add(
            0, receiver, self.hopping[..., None]*(field[sender]-field[receiver])[:, None, None])
        e = field.new_zeros(len(field), *self.weights.shape[1:]).index_add(
            0, receiver, self.weights*sent[sender][:, None])

        def sizes(squares, orders):
            """x^2/(1 + x^2) of the parts x of every symmetry l, s, p and d."""
            squares = [squares[:, l*l:(l+1)**2].mean(1) for l in orders]
            return [square/(1.+square) for square in squares]
        return self.readout(torch.cat(sizes(v.square().sum(-1), (0, 1, 2))+sizes(e.square(), (1, 2)), -1))+own+e[:, 0]

    def energy(self, moments):
        """What the exchange energy adds to that of the split bands, m.W m/4, by atom, beyond the atom with the mean
        moment."""
        return .25*((moments*self.field(moments)).sum(-1)-self.own*self.mean_moments**2)

    def constants(self):
        """W as a sparse matrix (atoms, atoms), the bonds of two atoms to all periodic images of each other summed."""
        own, pair, (sender, receiver) = (x.detach().cpu().numpy() for x in (self.own, self.pair, self.edge_index))
        return (sparse.diags(own)+sparse.csr_matrix((pair, (receiver, sender)), (len(own),)*2)).tocsr()


class SpinResponse(AtomicResponse):
    """AtomicResponse of a model with exchange, whose field s splits the bands D of every atom.

    The bands of the spin up lie s/2 higher on the axis of the potential, those of the spin down s/2 lower, and
    together they are the bands (D(x - s/2) + D(x + s/2))/2 of an atom without spin: the minimum over the charges is
    the same problem as without magnetism. The neutral atom fills either spin to its neutral level. It then has a
    moment m, half of the states of D from -s/2 to s/2, and has gained the energy int m ds/2.

    The fields around an atom change its features, and with them its response, its energy and its band opening
    (field_readout). What they add to the band opening lies at the neutral level of either spin, the gap of a magnetic
    insulator, and the band opening without fields at that of the atom without spin, where it costs a moment its
    energy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # what every element adds to the readout of its density of states (starting_states)
        self.species_dos = nn.Parameter(torch.zeros(len(self.species_bias), len(self.dos_centers)))
        nn.init.constant_(self.dos_readout.bias, DOS_START**.5)
        # what the fields around an atom add to its energy and to its band opening
        self.field_readout = nn.Linear(self.bias_readout.in_features, 2, bias=False)
        nn.init.zeros_(self.field_readout.weight)

    def states(self, hidden, attrs):
        # the square of an amplitude, which is zero in a gap
        return (self.dos_readout(hidden)+attrs@self.species_dos).square()

    def origin(self, bias, band_offset):
        # the neutral level stays on the inner half of the grid, among the states
        inner = .5*float(self.dos_centers[-1])
        return inner*torch.tanh(super().origin(bias, band_offset)/inner)

    def polarized(self, response, splitting, opening):
        """The moment m that the splitting gives the neutral atom, and the energy int m ds/2 that it gains."""
        bias, _, bands, _, _, band_offset, _, background = response
        origin, half = self.origin(bias, band_offset), .5*splitting
        return (.5*sum(side*self.charge(bands, origin+side*half, opening, background, origin)[0] for side in (1., -1.)),
                .5*sum(self.energy(bands, origin+shift, origin, opening, background) for shift in (half, -half)))

    def alone(self, chemical, vector, attrs, mask, splitting):
        """The atoms without the fields of others: their hidden features, their band opening, and the energy that they
        gain at splitting, that of their mean moments."""
        hidden = self.hidden(chemical, vector)
        response = self.read(hidden, vector, attrs, mask)
        return hidden, response[6], self.polarized(response, splitting, response[6])[1]

    def forward(self, chemical, vector, attrs, mask, alone, splitting, environment):
        """The response of the atoms at the splitting s of their bands, with environment, what the fields around them
        add to their features. Also returns the bands of the spin up in it with the moments of the neutral atoms, and
        the energy of the neutral atoms by the fields, counted from alone."""
        hidden, (free, gap, zero) = self.hidden(chemical+environment, vector), alone
        response = self.read(hidden, vector, attrs, mask)
        bias, dd_dE, bands, d0, amplitudes, band_offset, _, background = response
        energy, opening = (self.field_readout(hidden-free)*mask[..., None]).unbind(-1)
        moment, gained = self.polarized(response, splitting, gap)
        bands_up, bands_down = (self.shifted(bands, .5*(side*splitting[..., None]+gap[..., None]*self.dos_sides)
                                             / self.dos_width) for side in (1., -1.))
        return ((bias, dd_dE, bands_up+bands_down, d0, amplitudes, band_offset, opening, background),
                (self.closed(bands_up, .5), moment), energy-gained+zero)

    @staticmethod
    def shifted(bands, steps):
        """Half of the bands, moved up by steps, in units of their spacing: every state goes to the four energies of the
        grid around its place, by a cubic B-spline."""
        place = torch.arange(bands.shape[-1], device=bands.device)+steps
        base = torch.floor(place)
        f = place-base
        weights = torch.stack(((1.-f)**3, 3.*f**3-6.*f**2+4., -3.*f**3+3.*f**2+3.*f+1., f**3), -1)/12.
        index = (base[..., None]+torch.arange(-1, 3, device=bands.device)).long().clamp(0, bands.shape[-1]-1)
        return torch.zeros_like(bands).scatter_add(-1, index.flatten(-2), (bands[..., None]*weights).flatten(-2))


def functions_of(share, count):
    """count smooth functions (atoms, count) of the size of a moment, given as its share (atoms,) of the largest one."""
    return 1.-torch.cos(np.pi*torch.arange(1, count+1, device=share.device)*share.abs().clamp(max=1.)[:, None])


def splitting_of(field):
    """Splitting (atoms,) of the bands at the field (atoms, components): its size, with its sign for the one component
    of collinear moments."""
    return field[:, 0] if field.shape[1] == 1 else torch.sqrt(field.square().sum(-1)+1.e-24)


def largest(values, batch, graphs):
    """The largest size of the values (atoms, components) in every graph."""
    return values.new_zeros(graphs).index_reduce(0, batch, values.abs().amax(-1), 'amax')


@torch.no_grad()
def self_consistent(evaluate, coupling, moments, batch, graphs, steps, tolerance=1.e-6, history=20, near=.3):
    """The minimum of the energy in the valley that the moments (atoms, components) lie in: the moments, their energy
    (graphs,) and the largest change left. evaluate(moments) returns the energy and the moments of the bands that their
    field splits; at a minimum they are the same.

    A step goes to the moments of the bands. For neutral atoms this always lowers the energy, the sum of a convex
    energy and of the exchange, whose tangent is the field. The difference is the gradient of the energy in the metric
    W/2, and close to the minimum, where the largest change of a graph is below near (Bohr magnetons), the last history
    steps give its curvature (L-BFGS), for steps of up to near. A graph whose energy a step does not lower stays and
    tries half of it, down to a thousandth, and after a step that lowers it twice as much of the next."""
    def dot(field, values):
        return .5*moments.new_zeros(graphs).index_add(0, batch, (field*values).sum(-1))
    energy, answer = evaluate(moments)
    gradient, pairs = moments-answer, []
    share = softness = torch.ones_like(energy)
    for count in range(int(steps.max())):
        change = largest(gradient, batch, graphs)
        moving = (change >= tolerance) & (share > 1.e-3) & (count < steps)
        if not bool(moving.any()):
            break
        step, weights = -gradient, []
        for s, y, s_field, y_field, curvature in reversed(pairs):
            weights.append(torch.where(curvature > 0., dot(s_field, step)/curvature, 0.))
            step = step-weights[-1][batch][:, None]*y
        step = step*softness[batch][:, None]
        for s, y, s_field, y_field, curvature in pairs:
            weight = weights.pop()-torch.where(curvature > 0., dot(y_field, step)/curvature, 0.)
            step = step+weight[batch][:, None]*s
        step = step*(near/largest(step, batch, graphs).clamp(min=near))[batch][:, None]
        plain = (change > near) | (dot(coupling.field(gradient), step) >= 0.)
        step = torch.where(plain[batch][:, None], -gradient, step)*(share*moving)[batch][:, None]
        trial, answer = evaluate(moments+step)
        lower = moving & (trial <= energy+1.e-9*(1.+energy.abs()))
        energy, share = torch.where(lower, trial, energy), torch.where(lower, (2.*share).clamp(max=1.), .5*share)
        lower = lower[batch][:, None]
        moments, step, last = torch.where(lower, moments+step, moments), step*lower, gradient
        gradient = torch.where(lower, moments-answer, gradient)
        y = gradient-last
        s_field, y_field = coupling.field(step), coupling.field(y)
        curvature = dot(s_field, y)
        pairs = (pairs+[(step, y, s_field, y_field, curvature)])[-history:]
        softness = torch.where(curvature > 0., curvature/dot(y_field, y), softness)
    return moments, energy, float(change[steps > 0].max())


def magnetic_orders(matrix, moments, count):
    """The signs (count, atoms) of the collinear orders of moments of these sizes that the exchange matrix (atoms,
    atoms) favours most, all but the parallel one: the energy -1/4 sum_ij s_i C_ij s_j, C_ij = |m_i| W_ij |m_j|, is
    lowest along the leading eigenvectors of C (Luttinger and Tisza). Their signs are the orders, each after the one
    that it reaches as single atoms turn over while that lowers the energy. Nothing is drawn at random: the orders
    follow from the model."""
    size = np.abs(moments)
    # the small moments of the other atoms follow
    magnetic = size > .05*size.max(initial=0.)
    pairs = size[:, None]*matrix*size
    np.fill_diagonal(pairs, 0.)
    orders, seen = [], {(1.,)*len(size)}
    for vector in np.linalg.eigh(pairs)[1].T[::-1]:
        signs = np.where((vector >= 0.) | ~magnetic, 1., -1.)
        turned = signs.copy()
        for _ in range(10*len(size)):
            # what the energy changes when an atom turns over
            change = turned*(pairs@turned)
            atom = int(change.argmin())
            if change[atom] >= -1.e-9:
                break
            turned[atom] = -turned[atom]
        for order in (turned, signs):
            # moments all turned over are the same order
            order = np.where(magnetic, order*order[size.argmax()], 1.)
            if tuple(order) not in seen:
                seen.add(tuple(order))
                orders.append(order)
        if len(orders) >= count:
            break
    return np.array(orders[:count]).reshape(-1, len(size))


def single_turns(matrix, moments, count):
    """The moments with one atom turned over, of the count atoms that the exchange matrix holds least in their place."""
    held = moments*(matrix@moments-matrix.diagonal()*moments)
    atoms = [i for i in np.argsort(held) if abs(moments[i]) > .05*np.abs(moments).max()]
    return [np.where(np.arange(len(moments)) == i, -moments, moments) for i in atoms[:count]]


def starting_states(model, dataset, count=256, group=5):
    """Sets the mean and the largest moment of every element, and starts its density of states from a non-negative
    least-squares fit of their sum over the atoms to the density of states labels of count training frames. The bands of
    every atom are split by the exchange field that its own moment has at the start of the model, and their neutral
    level is the Fermi level. group neighbouring energies share a number, DOS_START where no label tells it. Returns the
    number of labels."""
    response, elements = model.response, len(model.atomic_numbers)
    # the moments (Bohr magnetons) of all atoms in the columns of their elements
    attrs = torch.cat([data.node_attrs for data in dataset])
    sizes = attrs*torch.cat([data.initial_magmoms.reshape(len(data.node_attrs), -1).norm(dim=-1, keepdim=True)
                             for data in dataset])
    largest_moments = sizes.amax(0)
    model.exchange.mean_moments.copy_(sizes.sum(0)/attrs.sum(0).clamp(min=1.))
    model.exchange.largest_moments.copy_(torch.where(
        largest_moments > 0., largest_moments.clamp(min=1.), model.exchange.largest_moments.cpu()))
    energies = response.dos_centers.double().cpu().numpy()
    # the last energies fill up their group
    energies = np.append(energies, energies[-1]+response.dos_width*np.arange(1, -len(energies) % group+1))
    energies = energies.reshape(-1, group).mean(1)
    width = group*response.dos_width
    labelled = [data for data in dataset if int(data.dos_shape.reshape(-1)[0]) > 0]
    design, target = [np.zeros((0, elements*len(energies)))], [np.zeros(0)]
    for data in labelled[::max(1, len(labelled)//count)]:
        atoms, energy, states = len(data.node_attrs), data.dos_energy.double().numpy(), data.dos.double().numpy()
        # the states of the label in every interval of energies that it holds
        step = energy[1]-energy[0]
        held = energies[np.abs(energies)+.5*width < energy[-1]]
        below, above = (np.interp(held+side*width, energy+.5*step, states.cumsum()*step) for side in (-.5, .5))
        moments = data.initial_magmoms.double().reshape(atoms, -1).norm(dim=-1).numpy()
        splitting = (EXCHANGE_START+np.nan_to_num(data.hubbard_u.double().numpy())/ORBITALS)*moments
        shares = np.zeros((len(held), elements, len(energies)))
        for element, split in zip(data.node_attrs.argmax(-1).tolist(), splitting):
            for shift in (.5*split, -.5*split):
                shares[:, element] += .5*np.clip(width-np.abs(held[:, None]-energies-shift), 0., None)/atoms
        design.append(shares.reshape(-1, elements*len(energies)))
        target.append((above-below)/atoms)
    design, target = np.concatenate(design), np.concatenate(target)
    weak = 1.e-2*np.sqrt(np.square(design).sum(0).max(initial=1.))*np.eye(design.shape[1])
    states = nnls(np.concatenate((design, weak)), np.concatenate((target, weak.sum(0)*DOS_START)))[0]
    states = states.reshape(elements, -1).repeat(group, 1)[:, :len(response.dos_centers)]
    states = torch.as_tensor(states).clamp(min=.1*DOS_START)
    with torch.no_grad():
        # the inverse of SpinResponse.states
        response.species_dos.copy_(states.sqrt()-response.dos_readout.bias.cpu())
    return len(labelled)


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
