import math

import numpy as np
import torch
from e3nn import o3
from graph_longrange.utils import FIELD_CONSTANT
from scipy.fft import next_fast_len
from scipy.special import i0 as bessel_i0
from torch.nn import functional as F

from .applied_potential import Slabs

# the Coulomb interaction of an isolated system is cut off where the overlap of two of its charges, a Gaussian sqrt(2)
# times as wide as they are, has fallen to exp(-ISOLATED_TAIL) of its peak
ISOLATED_TAIL = 9.
# cosines and sines (graphs x plane waves x atoms) from which a FourierSpace with mesh 'auto' takes a mesh
TABLE_SIZE = 2**25
# points of the mesh that carry an atom along each axis, and mesh points per plane wave of the model along each axis:
# together they set the accuracy of the structure factors, about 1e-9 of their size for 10 points and 2
MESH_WIDTH, MESH_OVERSAMPLING = 10, 2.
# elements of the largest temporary of a transform, atoms x mesh points of an atom x channels
MESH_CHUNK = 2**25
# the window is a power series in t below SERIES_EDGE, where the Bessel function is not differentiable twice in floats
SERIES_EDGE, SERIES_TERMS = 1.e-3, 12


def normal_density(x):
    return torch.exp(-.5*x*x)/math.sqrt(2*math.pi)


def normal_step(x):
    return .5*(1.+torch.erf(x/math.sqrt(2.)))


def window_moments(center, width, length):
    """Charge, first and second moment of a periodic unit Gaussian on the window [0, length), and its edge density."""
    mass = first = second = edge = torch.zeros_like(center)
    for n in (-1., 0., 1.):
        c = center+n*length
        a, b = -c/width, (length-c)/width
        pa, pb, part = normal_density(a), normal_density(b), normal_step(b)-normal_step(a)
        mass = mass+part
        first = first+c*part+width*(pa-pb)
        second = second+c.square()*part+2*c*width*(pa-pb)+width.square()*(part+a*pa-b*pb)
        edge = edge+pb/width
    return mass, first, second, edge


def window_derivatives(center, width, length, order):
    """Derivatives 0 to order of the periodic unit Gaussian at the window ends 0 and length."""
    ends = []
    for end in (0., length):
        values = [torch.zeros_like(center) for _ in range(order+1)]
        for n in (-1., 0., 1.):
            x = (end-center-n*length)/width
            density, hermite = normal_density(x)/width, [torch.ones_like(x), x]
            for j in range(1, order):
                hermite.append(x*hermite[j]-j*hermite[j-1])
            values = [value+(-1./width)**j*hermite[j]*density for j, value in enumerate(values)]
        ends.append(values)
    return ends


def solid_harmonics(order, vectors):
    """Solid harmonics |x|^l Y_lm of e3nn for l = 0 to order; l = 1 is x."""
    return o3.spherical_harmonics(list(range(order+1)), vectors, False, normalization='norm')


def component_orders(order):
    return [l for l in range(order+1) for _ in range(2*l+1)]


def phase_factors(order, sign, reference):
    """Real and imaginary part of (sign i)^l for every component of the harmonics to order."""
    cycle = reference.new_tensor([[1., 0.], [0., sign], [-1., 0.], [0., -sign]])
    factors = cycle[torch.tensor(component_orders(order), device=reference.device) % 4]
    return factors[:, 0], factors[:, 1]


def reciprocal_grid(cell, cutoff):
    """Odd FFT grid covering the sphere k < cutoff in every cell of the batch."""
    rcell = 2*math.pi*torch.linalg.inv(cell).transpose(-1, -2)
    limits = torch.ceil(torch.linalg.vector_norm(cell, dim=-1)*float(cutoff)/(2*math.pi)).long()
    shape = tuple(2*int(x)+1 for x in limits.max(0).values.detach().cpu())
    axes = [torch.fft.fftfreq(n, d=1./n, device=cell.device).to(cell) for n in shape]
    modes = torch.cartesian_prod(*axes)
    wave = torch.einsum("ki,gij->gkj", modes, rcell)
    k2 = wave.square().sum(-1)
    return wave, k2, k2 <= float(cutoff)**2, shape, modes


def isolated_coulomb(space, positions, pbc):
    """Coulomb kernel of every mode with the interaction cut off at the radius R of the cell in its non-periodic
    directions: 4 pi (1 - cos kR)/k^2 for a molecule or cluster (no periodic direction), the cylindrical cut-off of
    Rozzi et al., Phys. Rev. B 73, 205119 (2006) for a wire (one). Exact while the charges lie within R of each other
    and R from their images, a cell twice the size of the charges; a wire must be neutral."""
    cell, volume, k2 = space.cell, space.volume, space.k2
    rows = torch.arange(len(cell), device=cell.device)
    along = pbc.long().argmax(-1)
    axis = cell[rows, along]/torch.linalg.vector_norm(cell[rows, along], dim=-1, keepdim=True)
    # the heights of the cell, of its cross section for a wire
    heights = volume[:, None]/torch.linalg.vector_norm(torch.linalg.cross(cell.roll(-1, 1), cell.roll(-2, 1)), dim=-1)
    across = cell-(cell@axis[..., None])*axis[:, None, :]
    b, c = across[rows, (along+1) % 3], across[rows, (along+2) % 3]
    lengths = torch.stack((torch.linalg.vector_norm(b, dim=-1), torch.linalg.vector_norm(c, dim=-1)), -1)
    section = torch.linalg.vector_norm(torch.linalg.cross(b, c), dim=-1)/lengths.amax(-1)
    radius = .5*torch.where(space.wire, section, heights.amin(-1))
    # the spread of the charges: their atoms from the centre, across the axis of a wire, and the reach of their overlap
    atoms = space.pack(positions.detach())
    centre = (atoms*space.present[..., None]).sum(1)/space.present.sum(-1, keepdim=True)
    offset = atoms-centre[:, None]
    offset = offset-torch.where(space.wire[:, None, None], (offset@axis[..., None])*axis[:, None, :], 0.)
    spread = 2*(torch.linalg.vector_norm(offset, dim=-1)*space.present).amax(-1)+2*space.widest*math.sqrt(ISOLATED_TAIL)
    short = (space.isolated | space.wire) & (spread > radius)
    if bool(short.any()):
        i = int(torch.nonzero(short)[0])
        raise ValueError(f'An isolated system needs a cell at least {2*float(spread[i]):.1f} A across its non-periodic '
                         f'directions, twice the size of its charges, not {2*float(radius[i]):.1f} A: give it more vacuum')
    r = radius[:, None]
    k = k2.sqrt()
    sphere = FIELD_CONSTANT*torch.where(k2 > 0, (1.-torch.cos(k*r))/k2.clamp_min(1.e-30), .5*r.square())
    parallel = (space.wave*axis[:, None, :]).sum(-1).abs()*r
    plane = space.modes[None].expand(len(cell), -1, -1).gather(
        -1, along[:, None, None].expand(-1, k2.shape[1], 1)).squeeze(-1) == 0
    perpendicular = torch.where(plane, k*r, (k2-(parallel/r).square()).clamp_min(0.).sqrt()*r)
    j0, j1 = torch.special.bessel_j0(perpendicular), torch.special.bessel_j1(perpendicular)
    safe = torch.where(plane, 1., parallel)
    k0, k1 = torch.special.modified_bessel_k0(safe), torch.special.modified_bessel_k1(safe)
    cylinder = FIELD_CONSTANT/k2.clamp_min(1.e-30)*torch.where(
        plane, 1.-j0-perpendicular*torch.log(r)*j1, 1.+perpendicular*j1*k0-safe*j0*k1)
    return torch.where(space.isolated[:, None], sphere, cylinder)


def window_shape(width, oversampling):
    """Shape parameter of the Kaiser-Bessel window that makes the aliasing of its transform smallest (Beatty et al.,
    IEEE Trans. Med. Imaging 24, 799 (2005))."""
    return math.pi*math.sqrt(max((width/oversampling)**2*(oversampling-.5)**2-.8, 1.))


def window(t, shape):
    """Kaiser-Bessel window I_0(shape sqrt(t))/I_0(shape) of t = 1 - (2x/width)^2 >= 0, an entire function of t: near
    t = 0, the edge of the window, by its power series, so that its derivatives of every order are finite there."""
    y = .25*shape**2*t.clamp_max(SERIES_EDGE)
    series, term = torch.ones_like(t), torch.ones_like(t)
    for k in range(1, SERIES_TERMS+1):
        term = term*y/k**2
        series = series+term
    inner = torch.special.i0(shape*torch.sqrt(t.clamp_min(SERIES_EDGE)))
    return torch.where(t < SERIES_EDGE, series, inner)/float(bessel_i0(shape))


def window_transform(width, shape, modes, points):
    """Fourier transform of the window on a mesh of points points at the whole modes, int psi(x) cos(2 pi m x/points)
    dx over the width of the window, by Gauss-Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(max(128, 8*width))
    x = .5*width*nodes
    psi = bessel_i0(shape*np.sqrt(np.clip(1.-nodes**2, 0., None)))/bessel_i0(shape)
    return (.5*width*weights*psi*np.cos(2.*np.pi*np.outer(modes, x)/points)).sum(-1)


class _Spreading(torch.autograd.Function):
    """Mesh (channels, points) of the values (atoms, channels) of the atoms, each spread on its mesh points index
    (atoms, points of an atom) with weights. The derivatives of the three functions are written out with each other,
    so that the values at the mesh points of every atom, atoms x points of an atom x channels numbers, are not kept
    for them; they close under differentiation of any order."""

    @staticmethod
    def forward(ctx, weights, values, index, points):
        ctx.save_for_backward(weights, values, index)
        return _spread(weights, values, index, points)

    @staticmethod
    def backward(ctx, grad):
        weights, values, index = ctx.saved_tensors
        by_weights = by_values = None
        if ctx.needs_input_grad[0]:
            by_weights = _Sampling.apply(values, grad, index)
        if ctx.needs_input_grad[1]:
            by_values = _Interpolation.apply(weights, grad, index)
        return by_weights, by_values, None, None


class _Interpolation(torch.autograd.Function):
    """sum_s weights[n, s] mesh[c, index[n, s]] for every atom n and channel c, the transpose of a spreading."""

    @staticmethod
    def forward(ctx, weights, mesh, index):
        ctx.save_for_backward(weights, mesh, index)
        step = max(1, MESH_CHUNK//max(1, index.shape[1]*mesh.shape[0]))
        return torch.cat([torch.einsum('ns,cns->nc', weights[i:i+step], mesh[:, index[i:i+step]])
                          for i in range(0, len(index), step)])

    @staticmethod
    def backward(ctx, grad):
        weights, mesh, index = ctx.saved_tensors
        by_weights = by_mesh = None
        if ctx.needs_input_grad[0]:
            by_weights = _Sampling.apply(grad, mesh, index)
        if ctx.needs_input_grad[1]:
            by_mesh = _Spreading.apply(weights, grad, index, mesh.shape[1])
        return by_weights, by_mesh, None


class _Sampling(torch.autograd.Function):
    """sum_c values[n, c] mesh[c, index[n, s]] for every atom n and mesh point s of it, the derivative of a spreading
    and of an interpolation by their weights."""

    @staticmethod
    def forward(ctx, values, mesh, index):
        ctx.save_for_backward(values, mesh, index)
        step = max(1, MESH_CHUNK//max(1, index.shape[1]*mesh.shape[0]))
        return torch.cat([torch.einsum('nc,cns->ns', values[i:i+step], mesh[:, index[i:i+step]])
                          for i in range(0, len(index), step)])

    @staticmethod
    def backward(ctx, grad):
        values, mesh, index = ctx.saved_tensors
        by_values = by_mesh = None
        if ctx.needs_input_grad[0]:
            by_values = _Interpolation.apply(grad, mesh, index)
        if ctx.needs_input_grad[1]:
            by_mesh = _Spreading.apply(grad, values, index, mesh.shape[1])
        return by_values, by_mesh, None


def _spread(weights, values, index, points):
    step = max(1, MESH_CHUNK//max(1, index.shape[1]*values.shape[1]))
    mesh = values.new_zeros(values.shape[1], points)
    for i in range(0, len(index), step):
        part = (values[i:i+step].T[:, :, None]*weights[None, i:i+step]).flatten(1)
        mesh.index_add_(1, index[i:i+step].reshape(-1), part)
    return mesh


class FourierMesh:
    """Structure factors of the atoms of every graph on a mesh, in place of the cosines and sines of every atom at every
    plane wave: a nonuniform fast Fourier transform (Dutt and Rokhlin, SIAM J. Sci. Comput. 14, 1368 (1993)).

    The values of the atoms are spread on the points of a mesh in the cell with a Kaiser-Bessel window, the mesh is
    transformed, and the plane waves of the model are divided by the transform of the window; the transpose takes plane
    waves to the atoms. The sums over the plane waves inside the cutoff are those of FourierSpace to about 1e-9 of their
    size (MESH_WIDTH, MESH_OVERSAMPLING), and their cost grows with the atoms and with the volume of the cell, not with
    their product. The window is a smooth function of the positions, so forces and their derivatives follow by
    automatic differentiation.
    """

    def __init__(self, space, positions, width=None, oversampling=None):
        self.width = int(MESH_WIDTH if width is None else width)
        if self.width < 2 or self.width % 2:
            raise ValueError('The window of the mesh needs an even number of points')
        oversampling = float(MESH_OVERSAMPLING if oversampling is None else oversampling)
        self.counts, self.size = space.counts, space.size
        self.selected_mask = space.selected_mask
        w, shape = self.width, window_shape(self.width, oversampling)
        device, dtype = positions.device, positions.dtype
        fractional = torch.einsum('gnc,gcd->gnd', space.pack(positions), torch.linalg.inv(space.cell))
        offsets = torch.arange(1-w//2, w-w//2+1, device=device)
        modes = space.modes.round().long()
        self.points, self.weights, self.index, self.places = [], [], [], []
        for graph, count in enumerate(self.counts):
            m = modes[space.selected_indices[graph]]*self.selected_mask[graph][:, None]
            # mesh points along each axis: a size with a fast transform, at least oversampling for every plane wave of
            # the graph
            limits = m.abs().amax(0).tolist() if len(m) else [0, 0, 0]
            points = tuple(next_fast_len(max(int(math.ceil(oversampling*(2*limit+1))), 2), real=True)
                           for limit in limits)
            n1, n2, n3 = points
            half = n3//2+1
            u = fractional[graph, :count]*fractional.new_tensor(points)
            first = torch.floor(u.detach()).long()
            # mesh points (atoms, 3, w) of every atom along every axis, and the window at them
            point = first[..., None]+offsets
            t = 1.-(2.*(u[..., None]-point)/w).square()
            psi = window(t.clamp_min(0.), shape)
            point = point % point.new_tensor(points)[:, None]
            index = ((point[:, 0, :, None, None]*n2+point[:, 1, None, :, None])*n3+point[:, 2, None, None, :])
            weights = psi[:, 0, :, None, None]*psi[:, 1, None, :, None]*psi[:, 2, None, None, :]
            # the plane waves of the graph in the transform of the real mesh, which holds the half n3 >= 0 of them:
            # the place of each wave, whether it is the conjugate of the value there, and the place of its opposite
            down = m[:, 2] < 0
            flipped = torch.where(down[:, None], -m, m)
            place = ((flipped[:, 0] % n1)*n2+flipped[:, 1] % n2)*half+flipped[:, 2]
            opposite = ((-m[:, 0] % n1)*n2+-m[:, 1] % n2)*half+(-m[:, 2]).clamp(min=0)
            scale = torch.ones_like(self.selected_mask[graph], dtype=dtype)
            for axis in range(3):
                transform = window_transform(w, shape, np.arange(-limits[axis], limits[axis]+1), points[axis])
                scale = scale/torch.as_tensor(transform, dtype=dtype, device=device)[m[:, axis]+limits[axis]]
            self.points.append(points)
            self.weights.append(weights.flatten(1))
            self.index.append(index.flatten(1))
            self.places.append((place, opposite, down, m[:, 2] == 0, scale*self.selected_mask[graph]))

    def to_modes(self, values, detach=False):
        """sum_i v_i cos(k.r_i) and sum_i v_i sin(k.r_i) at the selected plane waves of every graph, for the values
        (graphs, atoms, channels) of the atoms."""
        rows = []
        for graph, count in enumerate(self.counts):
            n1, n2, n3 = self.points[graph]
            weights = self.weights[graph].detach() if detach else self.weights[graph]
            mesh = _Spreading.apply(weights, values[graph, :count], self.index[graph], n1*n2*n3)
            place, _, down, _, scale = self.places[graph]
            modes = torch.fft.rfftn(mesh.view(-1, n1, n2, n3), dim=(1, 2, 3)).flatten(1)[:, place]
            # sum_i v_i exp(-ik.r_i) = cosine - i sine; the waves with n3 < 0 are the conjugates of their opposites
            rows.append(((modes.real*scale).T, (torch.where(down, modes.imag, -modes.imag)*scale).T))
        return torch.stack([row[0] for row in rows]), torch.stack([row[1] for row in rows])

    def to_atoms(self, cosine, sine, detach=False):
        """sum_k cos(k.r_i) a_k + sin(k.r_i) b_k at every atom, for the values a = cosine and b = sine (graphs,
        waves, channels) of the selected plane waves."""
        rows = []
        for graph, count in enumerate(self.counts):
            n1, n2, n3 = self.points[graph]
            half = n3//2+1
            place, opposite, down, level, scale = self.places[graph]
            # Re sum_k c_k exp(ik.r), c = a - ib: the real mesh of the half spectrum (c_k + conj(c_-k))/2
            c = .5*torch.complex(cosine[graph], -sine[graph]).T*scale
            up = ~down
            spectrum = c.new_zeros(c.shape[0], n1*n2*half)
            spectrum = spectrum.index_add(1, place[up], c[:, up])
            lower = down | level
            spectrum = spectrum.index_add(1, opposite[lower], c[:, lower].conj())
            mesh = torch.fft.irfftn(spectrum.view(-1, n1, n2, half), s=(n1, n2, n3), dim=(1, 2, 3)).flatten(1)
            mesh = mesh*(n1*n2*n3)
            weights = self.weights[graph].detach() if detach else self.weights[graph]
            values = _Interpolation.apply(weights, mesh, self.index[graph])
            rows.append(torch.nn.functional.pad(values, (0, 0, 0, self.size-count)))
        return torch.stack(rows)


class FourierSpace(Slabs):
    """Fourier space of a batch of bulk cells, slabs, wires, molecules and clusters: its kernels, counter charge sheet
    and boundary terms, with the atoms packed as (graphs, atoms)."""

    def __init__(self, model, data, positions, mesh=False):
        super().__init__(model, data, positions)
        pbc, rows = data['pbc'].reshape(-1, 3).bool(), torch.arange(len(self.cell), device=positions.device)
        # no periodic direction (molecules and clusters) and one (wires): the Coulomb interaction cut off in the cell,
        # with the potential of the vacuum as the zero of the potential (absolute)
        self.isolated, self.wire = pbc.sum(-1) == 0, pbc.sum(-1) == 1
        self.absolute = self.isolated | self.wire
        self.wave, self.k2, self.mask, self.shape, self.modes = reciprocal_grid(self.cell, model.kspace_cutoff)
        self.ngrid = math.prod(self.shape)
        self.batch, ptr = data['batch'], data['ptr']
        self.counts = (ptr[1:]-ptr[:-1]).detach().cpu().tolist()
        self.size = max(self.counts)
        self.slot = torch.arange(len(positions), device=positions.device)-ptr[:-1][self.batch]
        self.present = positions.new_zeros((len(self.counts), self.size))
        self.present[self.batch, self.slot] = 1.
        self.width = model.density_width
        # the last minimum of the energy at these positions, where the next one starts (PotentialResponse.minimum)
        self.solutions = {}
        # the widest charges of a cell: the conduction states of an excited state are up to twice as wide
        excited = data.get('excited_electrons')
        self.widest = self.width*(1. if excited is None else 1.+(excited.reshape(-1) != 0.).to(self.volume))
        # the mean potential of a periodic cell is zero; that of an isolated system follows its charges and the
        # local potentials of its atoms
        active = self.mask & ((self.k2 > 0) | self.absolute[:, None])
        self.coulomb = torch.where(active, FIELD_CONSTANT/self.k2.clamp_min(1.e-30), 0.)
        if bool(self.absolute.any()):
            if bool((self.wire & (data['total_charge'].reshape(-1) != 0)).any()):
                raise ValueError('A charged wire has no finite energy: a wire must be neutral')
            self.coulomb = torch.where(active & self.absolute[:, None],
                                       isolated_coulomb(self, positions, pbc), self.coulomb)
        self.planar = (self.modes[None]*pbc[:, None]).abs().sum(-1) == 0
        self.axial = self.planar & active & self.slab[:, None]
        self.order = self.modes[None].expand(len(self.counts), -1, -1).gather(
            -1, self.axes[:, None, None].expand(-1, len(self.modes), 1)).squeeze(-1)
        self.attrs = self.pack(data['node_attrs'])
        # the sheet of counter charge in the modes of the cell, and its energy with the boundary terms of the slab
        phase = -torch.einsum('gkc,gc->gk', self.wave, self.counter_center)
        profile = torch.exp(-.5*self.k2*self.counter_width[:, None].square())*self.planar
        self.counter_density = ((self.counter_charge*self.counter_present/self.volume)[:, None]*profile
                                * torch.complex(phase.cos(), phase.sin())*self.mask)
        self.counter_energy = (self.sheet_energy+.5*self.slab_factor*self.counter_moment.square()
                               - self.field*self.counter_moment)

        # the nonzero modes inside the cutoff, a half space of them first
        n1, n2, n3 = self.modes.unbind(-1)
        half = active & ((n1 > 0) | ((n1 == 0) & ((n2 > 0) | ((n2 == 0) & (n3 > 0)))))
        size = active.shape[1]
        keys = torch.arange(size, device=positions.device)+size*((~half).long()+2*(~active).long())
        keys = keys.sort(-1).values[:, :int(active.sum(-1).max())]
        self.selected_mask = keys < 2*size
        self.selected_indices = keys % size
        self.half_count = int(half.sum(-1).max())
        self.half_mask = keys[:, :self.half_count] < size

        def selected(value):
            mask = self.selected_mask.reshape(*self.selected_mask.shape, *([1]*(value.ndim-2)))
            return value[rows[:, None], self.selected_indices]*mask
        self.max_l, self.completion_max_l = model.max_l, model.completion_max_l
        self.num_moments = (self.max_l+1)**2
        self.k, k2 = selected(self.wave), selected(self.k2)
        self.packed = self.pack(positions)
        # the cosines and sines of every atom at every plane wave, or with mesh a mesh that gives their sums
        # (FourierMesh, to_modes and to_atoms); with mesh 'auto', a mesh when the cosines and sines are many
        self.mesh = self.solver_mesh = self.co = self.si = None
        if mesh == 'auto':
            mesh = len(self.counts)*self.selected_mask.shape[1]*self.size > TABLE_SIZE
        if mesh:
            width, solver_width, oversampling = (getattr(model, name, None) for name in (
                'mesh_width', 'mesh_solver_width', 'mesh_oversampling'))
            self.mesh = self.solver_mesh = FourierMesh(self, positions, width, oversampling)
            # the linear solves of the iterative minimum take a narrower window, at positions held
            if solver_width is not None and int(solver_width) < self.mesh.width:
                self.solver_mesh = FourierMesh(self, positions.detach(), solver_width, oversampling)
        else:
            phase = torch.einsum('gkc,gnc->gkn', self.k, self.pack(positions))
            self.co = phase.cos()*self.present[:, None, :]*self.selected_mask[..., None]
            self.si = phase.sin()*self.present[:, None, :]*self.selected_mask[..., None]
        self.smooth = torch.exp(-.5*self.width**2*k2)*self.selected_mask
        self.harmonics = solid_harmonics(max(self.max_l, self.completion_max_l, 1), self.k)
        inside = self.selected_mask[..., None]
        self.radial = torch.exp(-.5*k2[..., None]*model.source_widths.to(positions).square())*inside
        self.poisson = -selected(self.coulomb)
        self.zn = ((self.pack(positions)-self.origin[:, None])*self.normal[:, None]).sum(-1)*self.present
        self.counter_coulomb = selected(torch.view_as_real(-self.coulomb*self.counter_density))
        self.kernels = coefficient_kernels(self, (2*math.pi)**1.5*self.width**3)

    def pack(self, values):
        result = values.new_zeros((len(self.counts), self.size, *values.shape[1:]))
        result[self.batch, self.slot] = values
        return result

    def unpack(self, values):
        return values[self.batch, self.slot]

    def to_modes(self, values, detach=False, solver=False):
        """sum_i v_i cos(k.r_i) and sum_i v_i sin(k.r_i) at the selected plane waves, for the values (graphs, atoms,
        channels) of the atoms. With detach, at positions held: no derivative by them. With solver, on the mesh of the
        linear solves, at positions held."""
        if self.mesh is not None:
            return (self.solver_mesh if solver else self.mesh).to_modes(values, detach)
        if detach or solver:
            return torch.bmm(self.co.detach(), values), torch.bmm(self.si.detach(), values)
        return torch.bmm(self.co, values), torch.bmm(self.si, values)

    def to_atoms(self, cosine, sine, detach=False, solver=False):
        """sum_k cos(k.r_i) a_k + sin(k.r_i) b_k at every atom, for the values a = cosine and b = sine (graphs, waves,
        channels) of the selected plane waves. With detach or solver, as to_modes."""
        if self.mesh is not None:
            return (self.solver_mesh if solver else self.mesh).to_atoms(cosine, sine, detach)
        if detach or solver:
            return (torch.bmm(self.co.detach().transpose(1, 2), cosine)
                    + torch.bmm(self.si.detach().transpose(1, 2), sine))
        return torch.bmm(self.co.transpose(1, 2), cosine)+torch.bmm(self.si.transpose(1, 2), sine)

    def ramp(self, field, width=None):
        """Fourier coefficients of the sawtooth of a normal field, smoothed to width, its jump at the plane."""
        safe = torch.where(self.axial, self.order, torch.ones_like(self.order))
        phase = -2*math.pi*safe*self.branch[:, None]
        amplitude = field[:, None]*self.length[:, None]/(2*math.pi*safe)
        width = self.width if width is None else width
        amplitude = amplitude*torch.exp(-.5*width**2*self.k2)*self.axial
        return torch.complex(-amplitude*phase.sin(), amplitude*phase.cos())

    def vacuum_level(self, state, num_sources, wide=None):
        """Vacuum potential of the charges above the slab, without the applied field: -(K/2V) times the second
        moment of the planar charge density from the dipole correction plane, in closed form. With wide, the charges
        of the conduction states (conduction_states) too."""
        L, V, sigma = self.length, self.volume, self.width
        u = (self.zn+.5*L[:, None]).remainder(L[:, None])*self.present
        width, length = torch.full_like(u, sigma), L[:, None]
        mass, first, second, edge = window_moments(u, width, length)
        m2 = (state[..., 0]*(second-sigma**2*mass)*self.present).sum(-1)
        if self.max_l > 0:
            # second moments of the multipoles, by parts from the ends of the window
            scales = sigma**self.normal.new_tensor(component_orders(self.max_l))
            planar = state[..., :self.num_moments]*(solid_harmonics(self.max_l, self.normal)*scales)[:, None, :]
            start, end = window_derivatives(u, width, length, self.max_l-1) if self.max_l > 1 else (None, None)
            for l in range(1, self.max_l+1):
                if l == 1:
                    integral = length.square()*edge-2*first
                elif l == 2:
                    integral = length.square()*end[1]-2*length*end[0]+2*mass
                else:
                    integral = length.square()*end[l-1]-2*length*end[l-2]+2*(end[l-3]-start[l-3])
                m2 = m2+((-1)**l*integral*planar[..., l*l:(l+1)**2].sum(-1)*self.present).sum(-1)
        u_cc = (((self.counter_center-self.origin)*self.normal).sum(-1)+.5*L).remainder(L)
        m2 = m2+self.counter_charge*window_moments(u_cc, self.counter_width, L)[2]
        if wide is not None:
            states = wide.shape[1]
            mass, _, second, _ = window_moments(u[:, :states], torch.sqrt(sigma**2+self.conduction_extent), length)
            m2 = m2+(wide*(second-sigma**2*mass)).sum(-1)
        amplitudes = state[..., self.num_moments:self.num_moments+num_sources].sum((-1, -2))
        top = -FIELD_CONSTANT/(2*V)*m2-amplitudes*(2*math.pi)**1.5*sigma**3/V+self.vacuum_reference
        return top*self.slab

    def expand(self, value):
        output = value.new_zeros((len(self.counts), self.k2.shape[1], value.shape[-1]))
        return output.scatter_add(1, self.selected_indices[..., None].expand_as(value),
                                  value*self.selected_mask[..., None])

    def multipole_terms(self):
        """Hessian of the multipoles and their drive by the counter charge and the field, (component, atom)."""
        if not hasattr(self, 'hessian'):
            self.hessian = moment_kernels(self)
        return self.hessian, self.multipole_drive()

    def multipole_drive(self):
        """Drive of the multipoles by the counter charge and the field, (component, atom)."""
        if not hasattr(self, 'drive'):
            slope = self.field-self.slab_factor*self.counter_moment
            linear = (slope[:, None]*self.zn)[..., None]
            if self.max_l > 0:
                normal = (self.width*slope)[:, None]*self.normal
                linear = torch.cat((linear, normal[:, None, :].expand(-1, self.size, -1)), -1)
            drive = moment_projection(self.counter_coulomb, self)+F.pad(linear, (0, self.num_moments-linear.shape[-1]))
            self.drive = (drive*self.present[..., None]).transpose(1, 2).flatten(1)
        return self.drive

    def conduction_states(self, extent, mask):
        """Gives the first atoms of every graph conduction states (mask, (graphs, states)): sites of their own, whose
        charges are Gaussians of squared width extent (A^2) above that of the other charges. Returns the rows of
        their charges in the Hessian of the electrostatic energy, with the multipole coefficients (component, atom)
        and with each other, and their drive by the counter charge and the field."""
        states = mask.shape[1]
        self.conduction_extent = extent*mask
        self.conduction_form = torch.exp(-.5*self.k.square().sum(-1, keepdim=True)*extent[:, None, :]) \
            * self.selected_mask[..., None]*mask[:, None, :]
        modes, weight, dipole = moment_modes(self)
        form = self.conduction_form[:, :self.half_count]
        wide = modes[..., :states]*torch.cat((form, form), 1)
        slab = self.slab_factor[:, None, None]*dipole[:, None, :states]*mask[:, None, :]
        present = self.present[:, None, :].expand(-1, self.num_moments, -1).flatten(1)
        cross = (modes.transpose(1, 2)@(weight*wide)+slab*dipole[..., None])*present[..., None]
        own = wide.transpose(1, 2)@(weight*wide)+slab*dipole[:, :states, None]*mask[..., None]
        slope = self.field-self.slab_factor*self.counter_moment
        return cross, own, conduction_projection(self.counter_coulomb, self)+slope[:, None]*self.zn[:, :states]*mask


    def conduction_sites(self, extent, mask, elements):
        """Gives the first atoms of every graph conduction states as conduction_states does, without the rows of their
        charges in the Hessian (iterative minimum): returns their drive by the counter charge and the field. elements
        is the squared width above that of the other charges of every element, extent that of every atom."""
        states = mask.shape[1]
        self.conduction_extent = extent*mask
        self.conduction_mask = mask
        k2 = self.k.square().sum(-1, keepdim=True)
        if self.mesh is None:
            self.conduction_form = torch.exp(-.5*k2*extent[:, None, :])*self.selected_mask[..., None]*mask[:, None, :]
        else:
            # one form factor for every element, which the mesh takes as a channel, in place of one for every atom
            self.conduction_form = torch.exp(-.5*k2*elements)*self.selected_mask[..., None]
        slope = self.field-self.slab_factor*self.counter_moment
        return conduction_projection(self.counter_coulomb, self)+slope[:, None]*self.zn[:, :states]*mask


def coefficient_kernels(space, source_volume):
    """Fourier kernels of the density of the Gaussian multipoles to max_l, then of the potential of the local
    amplitudes to completion_max_l."""
    sigma, count = space.width, space.num_moments
    scales = space.k.new_tensor([sigma**l for l in component_orders(max(space.max_l, space.completion_max_l))])
    shapes = space.harmonics[..., :len(scales)]*scales
    re, im = phase_factors(space.max_l, -1., space.k)
    multipoles = space.smooth[..., None]*shapes[..., :count]
    real, imag = [multipoles*re], [multipoles*im]
    re, im = phase_factors(space.completion_max_l, 1., space.k)
    for l in range(space.completion_max_l+1):
        block = slice(l*l, (l+1)**2)
        amplitudes = (space.radial*source_volume)[..., None]*shapes[..., None, block]
        real.append((amplitudes*re[block]).flatten(-2))
        imag.append((amplitudes*im[block]).flatten(-2))
    ivol = space.volume.reciprocal()[:, None, None]
    return torch.cat(real, -1)*ivol, torch.cat(imag, -1)*ivol


def coefficient_contributions(state, space):
    """Density modes of the multipoles and potential modes of the local amplitudes, as (real, imag)."""
    cosine, sine = space.to_modes(state)
    kr, ki = space.kernels
    real = kr*cosine+ki*sine
    imag = ki*cosine-kr*sine
    count = space.num_moments
    return (torch.stack((real[..., :count].sum(-1), imag[..., :count].sum(-1)), -1),
            torch.stack((real[..., count:].sum(-1), imag[..., count:].sum(-1)), -1))


def amplitude_spectrum(amplitudes, space):
    """Potential modes of the local amplitudes, as (real, imag)."""
    kr, ki = (kernel[..., space.num_moments:] for kernel in space.kernels)
    cosine, sine = space.to_modes(amplitudes)
    return torch.stack(((kr*cosine+ki*sine).sum(-1), (ki*cosine-kr*sine).sum(-1)), -1)


def gaussian_modes(values, width, space):
    """Fourier modes sum_i v_i exp(-ik.r_i) exp(-k^2 width^2/2) / V of Gaussians of a width (A) on the atoms that hold
    the values (graphs, atoms), as (real, imag)."""
    cosine, sine = space.to_modes(values[..., None])
    modes = space.expand(torch.cat((cosine, -sine), -1))*torch.exp(-.5*width**2*space.k2)[..., None]
    # the mean of a periodic cell, outside its selected modes
    total = torch.stack((((space.k2 == 0) & ~space.absolute[:, None])*values.sum(-1, keepdim=True),
                         torch.zeros_like(space.k2)), -1)
    return (modes+total)/space.volume[:, None, None]


def moment_projection(total, space):
    """Energy per multipole coefficient of the potential modes total, width^l R_lm(grad) phi on the density."""
    count = space.num_moments
    re, im = phase_factors(space.max_l, -1., space.k)
    shape = space.smooth[..., None]*space.harmonics[..., :count]
    a, b = shape*re, -shape*im
    vr, vi = total[..., 0, None], total[..., 1, None]
    sampled = space.to_atoms(vr*a+vi*b, vr*b-vi*a)
    return sampled*space.k.new_tensor([(-space.width)**l for l in component_orders(space.max_l)])


def conduction_projection(total, space):
    """Energy per charge of the conduction states (conduction_states) of the potential modes total."""
    if space.mesh is not None:
        return conduction_samples(total[..., 0, None], total[..., 1, None], space).squeeze(-1)
    form = space.smooth[..., None]*space.conduction_form
    states = form.shape[-1]
    return ((space.co[..., :states]*total[..., 0, None]-space.si[..., :states]*total[..., 1, None])*form).sum(1)


def conduction_density(charges, space):
    """Density modes of the charges of the conduction states (conduction_states), as (real, imag)."""
    if space.mesh is not None:
        return torch.cat(conduction_modes(charges[..., None], space), -1)
    form = space.smooth[..., None]*space.conduction_form/space.volume[:, None, None]
    states = form.shape[-1]
    return torch.cat(((space.co[..., :states]*form)@charges[..., None],
                      -(space.si[..., :states]*form)@charges[..., None]), -1)


def conduction_modes(charges, space, detach=False, solver=False):
    """Density modes (real, imag), each (graphs, waves, columns), of columns of charges (graphs, states, columns) of the
    conduction states (conduction_sites). With detach, at positions and widths held; with solver, on the mesh of the
    linear solves."""
    form = space.smooth[..., None]*space.conduction_form/space.volume[:, None, None]
    form = form.detach() if detach or solver else form
    states, columns = charges.shape[1:]
    if space.mesh is None:
        co, si = space.co[..., :states], space.si[..., :states]
        co, si = (co.detach(), si.detach()) if detach or solver else (co, si)
        return (co*form)@charges, -(si*form)@charges
    # the charges of every element are a channel of the mesh
    values = (charges[:, :, None, :]*space.attrs[:, :states, :, None]*space.conduction_mask[..., None, None]).flatten(2)
    cosine, sine = space.to_modes(F.pad(values, (0, 0, 0, space.size-states)), detach, solver)
    form = form[..., None]
    return ((cosine.unflatten(-1, (-1, columns))*form).sum(2), -(sine.unflatten(-1, (-1, columns))*form).sum(2))


def conduction_samples(real, imag, space, detach=False, solver=False):
    """Energy per charge (graphs, states, columns) of the conduction states (conduction_sites) of columns of potential
    modes real and imag (graphs, waves, columns). With detach and solver as conduction_modes."""
    form = space.smooth[..., None]*space.conduction_form
    form = form.detach() if detach or solver else form
    if space.mesh is None:
        states = form.shape[-1]
        co, si = space.co[..., :states], space.si[..., :states]
        co, si = (co.detach(), si.detach()) if detach or solver else (co, si)
        return (co*form).transpose(1, 2)@real-(si*form).transpose(1, 2)@imag
    states, columns = space.conduction_mask.shape[1], real.shape[-1]
    sampled = space.to_atoms((form[..., None]*real[:, :, None, :]).flatten(2),
                             (-form[..., None]*imag[:, :, None, :]).flatten(2), detach, solver)
    sampled = sampled[:, :states].unflatten(-1, (-1, columns))
    return (sampled*space.attrs[:, :states, :, None]).sum(2)*space.conduction_mask[..., None]


def moment_modes(space):
    """Modes of the multipole coefficients, columns (component, atom), over half of the wave vectors, their weights in
    the electrostatic energy, and the dipoles of the coefficients normal to a slab."""
    half, count, size = space.half_count, space.num_moments, space.size
    re, im = phase_factors(space.max_l, -1., space.k)
    scales = space.k.new_tensor([space.width**l for l in component_orders(space.max_l)])
    shape = (space.harmonics[:, :half, :count]*scales)[..., None]
    co, si = space.co[:, :half, None, :], space.si[:, :half, None, :]
    modes = torch.cat((shape*(re[:, None]*co+im[:, None]*si), shape*(im[:, None]*co-re[:, None]*si)), 1).flatten(2)
    weight = (2*space.half_mask*space.smooth[:, :half].square()*-space.poisson[:, :half]
              / space.volume[:, None])
    dipole = [space.zn[:, None, :]]
    if space.max_l > 0:
        dipole.append((space.width*space.normal)[..., None].expand(-1, -1, size))
    dipole = F.pad(torch.cat(dipole, 1), (0, 0, 0, count-min(count, 4))).flatten(1)
    return modes, torch.cat((weight, weight), 1)[..., None], dipole


def moment_kernels(space):
    """Hessian of the electrostatic energy in the multipole coefficients, rows and columns (component, atom)."""
    modes, weight, dipole = moment_modes(space)
    matrix = modes.transpose(1, 2)@(weight*modes)
    matrix = matrix+space.slab_factor[:, None, None]*dipole[..., None]*dipole[:, None, :]
    present = space.present[:, None, :].expand(-1, space.num_moments, -1).flatten(1)
    return matrix*present[..., None]*present[:, None, :]


def upstream_basis(moments, max_l):
    """Multipoles in the basis of MACE-SCF, the solid harmonics of (y, z, x)."""
    # on the CPU, so that no linear algebra of e3nn runs on the GPU
    cycle = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]], dtype=moments.dtype)
    rotation = torch.block_diag(*[o3.Irrep(l, 1).D_from_matrix(cycle) for l in range(max_l+1)])
    return moments@rotation.T.to(moments.device)
