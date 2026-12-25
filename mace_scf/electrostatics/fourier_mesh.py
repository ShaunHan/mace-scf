import math

import numpy as np
import torch
from scipy.fft import next_fast_len
from scipy.special import i0 as bessel_i0

# points of the mesh that carry an atom along each axis, and mesh points per plane wave of the model along each axis:
# together they set the accuracy of the structure factors, about 1e-9 of their size for 10 points and 2
MESH_WIDTH, MESH_OVERSAMPLING = 10, 2.
# elements of the largest temporary of a transform, atoms x mesh points of an atom x channels
MESH_CHUNK = 2**25
# the window is a power series in t below SERIES_EDGE, where the Bessel function is not differentiable twice in floats
SERIES_EDGE, SERIES_TERMS = 1.e-3, 12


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
