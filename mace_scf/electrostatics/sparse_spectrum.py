"""sum_i q(lambda_i) over the eigenvalues of a sparse Hermitian matrix without its diagonalization, for the orbital
term of a frame of many atoms (Hybridization with solver 'sparse').

q(x) = (sqrt(x^2 + D^2) - sqrt(x^2 + d^2))/2, the band energy near the Fermi level (near_energy), is an integral of
logarithms: sqrt(x^2 + c^2) = c + (1/pi) int_c^oo rho/sqrt(rho^2 - c^2) log(1 + x^2/rho^2) drho. The sum over the
eigenvalues of H is therefore a sum over poles i rho_p on the imaginary axis (pole_expansion),

    sum_i q(lambda_i) = n (D - d)/2 + sum_p c_p (2 log|det(H - i rho_p)| - 2 n log rho_p) + t tr H^2,

to a set tolerance for every eigenvalue, about 40 poles for 1e-9 eV at d = 0.001 eV. The determinants are those of
sparse matrices: the atoms are ordered by nested dissection of their bond graph (dissection), and the matrix is
eliminated front by front (log_determinants), all poles and wave vectors at once. The cost grows with the atoms for a
chain, a ribbon or a tube, with their power 3/2 for a sheet or a slab and with their square for a solid bonded in three
dimensions, in place of their cube. Derivatives follow by automatic differentiation, of any order.
"""
import functools
import math

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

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
