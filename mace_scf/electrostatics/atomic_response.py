import functools
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fourier_space import solid_harmonics

RESPONSE_SCALE = .02
# smallest background density of states (e/V), so that every charge has a finite level
DOS_FLOOR = 1.e-5
# background density of states (e/V) of every atom at the start
BACKGROUND_START = 1.e-3
# background density of states (e/V) per unit of its readout
BACKGROUND_SCALE = 1.e-3
# density of states (e/V) of every atom at every energy at the start
DOS_START = .1
# the states of an atom reach as far to either side as the farthest state, of a solid or a molecule, that the training
# labels hold from the Fermi level, and ENERGY_ROOM (eV) further, the room for its level to move with its potential, in
# the training frames and beyond them (states_range of potential_response); ENERGY_RANGE (eV) without such labels
ENERGY_RANGE, ENERGY_ROOM = 10., 2.
# spacing and Gaussian width (eV) of the energies of the states
RESOLUTION = 0.1
# a Gaussian step is one or zero beyond REACH energy spacings, to 1e-17
REACH = 6
# insulating atom charge constraint: the states of an atom further than the range (eV) from its neutral level keep
# the electrons of the neutral atom; a state leaves the range as a Gaussian step as wide as the states. The default
# range, set per run by insulating_level_range, is the middle of the ranges that keep the chemistry and remove the
# dielectric breakdown of the water (1.3 to 1.7 eV at IrO2(110))
INSULATING_LEVEL_RANGE = 1.5
# Boltzmann constant (eV/K)
BOLTZMANN = 8.617333262e-5
# what a carrier adds to the band opening of an excited atom (V/e) per unit of the number of its element, and the
# range of that number around zero over which it sets in (excitation_opening)
EXCITATION_OPENING, EXCITATION_ONSET = 40., 1./700.
# electrons in either closed shell of an atom, the core at the lowest of its energies and the continuum at the highest
CLOSED_SHELL = 8.
# how sharply, in levels, the middle of a level is found in the states that it passes (AtomicResponse.edge)
LEVEL_WIDTH = .2
# Gaussian steps whose sum is the Fermi-Dirac function (fermi_nodes): its occupations to 1.2e-4, and its tails to 1%
# down to exp(-30)
FERMI_NODES = 8


@functools.lru_cache
def fermi_nodes(count=FERMI_NODES):
    """Gauss nodes v and weights c of the distribution of K^2, K Kolmogorov distributed. The logistic distribution is a
    scale mixture of Gaussians of standard deviation 2K (Stefanski 1991), so that the Fermi-Dirac function of an
    electronic temperature T is sum_k c_k erfc(e/s_k)/2, s_k^2 = 8 v_k (k_B T)^2, exact as count grows; one node is
    the Sommerfeld width s^2 = 2 (pi k_B T)^2/3, and count nodes keep the Sommerfeld series to (k_B T)^(4 count - 2)."""
    k = np.linspace(0., 8., 400001)[1:]
    j = np.arange(1, 11)[:, None]
    # the Kolmogorov distribution function by its two series, on intervals whose centres carry their masses
    distribution = np.where(
        k < 1., np.sqrt(2.*np.pi)/k*np.exp(-(2*j-1)**2*np.pi**2/(8.*np.minimum(k, 1.)**2)).sum(0),
        1.-2.*((-1.)**(j-1)*np.exp(-2.*j**2*np.maximum(k, 1.)**2)).sum(0))
    mass, square = np.diff(distribution, prepend=0.), (k-.5*k[0])**2
    # the Stieltjes procedure: the recurrence of the orthogonal polynomials of the masses, and its Jacobi matrix
    a, b = np.zeros(count), np.zeros(count)
    previous, current, norm_previous = np.zeros_like(k), np.ones_like(k), 1.
    for i in range(count):
        norm = mass@current**2
        a[i], b[i] = mass@(square*current**2)/norm, norm/norm_previous
        previous, current, norm_previous = current, (square-a[i])*current-(b[i] if i else 0.)*previous, norm
    nodes, vectors = np.linalg.eigh(np.diag(a)+np.diag(np.sqrt(b[1:]), 1)+np.diag(np.sqrt(b[1:]), -1))
    return nodes, b[0]*vectors[0]**2


def thermal_widths(width, temperature):
    """Widths (cells, nodes) and weights (nodes,) of the Gaussian steps whose sum fills states of width width with the
    Fermi-Dirac function at the electronic temperature (K, (cells, 1)), convolved with their own Gaussian: exact at
    zero temperature, where every width is width, and when the temperature is far wider than the states."""
    nodes, weights = fermi_nodes()
    thermal = BOLTZMANN*temperature
    return torch.sqrt(width**2+8.*thermal.square()*thermal.new_tensor(nodes)), thermal.new_tensor(weights)


def thermal_fill(place, width, thermal=None):
    """Electrons, density of states and integral of the electrons over the level of states of width width at place
    below the level (cells, atoms, energies), in units of width: a Gaussian step of width width, or with thermal
    (thermal_widths) the Fermi-Dirac filling at an electronic temperature."""
    if thermal is None:
        x = place/width
        step, density = gaussian_step(x), gaussian(x)
        return step, density, x*step+.5*density
    widths, weights = thermal
    t = widths[:, None, None, :]
    x = place[..., None]/t
    step, density = gaussian_step(x), gaussian(x)
    return ((step*weights).sum(-1), (density*(width/t)*weights).sum(-1),
            ((x*step+.5*density)*(t/width)*weights).sum(-1))


def positive(x):
    return RESPONSE_SCALE*(F.softplus(x+math.log(math.expm1(1.)))+1.e-6)


def gaussian(x):
    return torch.exp(-x*x)/math.sqrt(math.pi)


def gaussian_step(x):
    return .5*torch.erfc(-x)


def vector_asinh(vector):
    squared = vector.square().sum(-1, keepdim=True)
    threshold = math.sqrt(torch.finfo(vector.dtype).eps)
    norm = squared.clamp_min(threshold).sqrt()
    small = squared.clamp_max(threshold)
    series = 1.-small/6.+3.*small.square()/40.
    return vector*torch.where(squared < threshold, series, torch.asinh(norm)/norm)


def vector_harmonics(vector, order):
    """Solid harmonics of order 1 to order of every vector channel, (..., channels, components)."""
    return vector if order <= 1 else torch.cat((vector, solid_harmonics(order, vector)[..., 4:]), -1)


def passed_states(band, place, width, runs):
    """The function passed(moves) of the states (e) that every atom passes when its level moves by moves energy
    spacings, and of its density of states (e/V) at the moved level. band and place are (..., atoms, energies), moves
    (K,) whole spacings or (..., 1, K).

    The energies come in runs of equal spacing: the states of a run below the level are a running sum, and only the
    2 REACH states around the level need their Gaussian steps.
    """
    size, around = band.shape[-1]//runs, torch.arange(-REACH, REACH, device=band.device)
    band = band.reshape(*band.shape[:-1], runs, size)
    first = place.reshape(*place.shape[:-1], runs, size)[..., :1]/width
    running, padded = F.pad(band.cumsum(-1), (1, 0)), F.pad(band, (1, 1))

    def read(whole, fraction):
        near = padded.gather(-1, (whole[..., None]-around).clamp(-1, size).flatten(-2)+1).unflatten(-1, (-1, 2*REACH))
        fraction = fraction[..., None]+around
        return (running.gather(-1, (whole-REACH+1).clamp(0, size))+(gaussian_step(fraction)*near).sum(-1),
                (gaussian(fraction)*near).sum(-1))
    base = torch.floor(first)
    start = read(base.long(), first-base)[0]

    def passed(moves):
        if moves.is_floating_point():
            level = first+moves.unsqueeze(-2)
            whole = torch.floor(level)
            steps, states = read(whole.long(), level-whole)
        else:
            steps, states = read(base.long()+moves, first-base)
        return ((steps-start)*width).sum(-2), states.sum(-2)
    return passed


class AtomicResponse(nn.Module):
    """Response of every atom, read from the scalars and vectors of all layers: its bias (neutral level), dd_dE,
    permanent moments d0, local amplitudes, and its density of states with band offset, band opening, background and,
    for spin-polarized data, spin splitting.

    The density of states is a sum of Gaussians on a grid of energies with no energy at its centre. The band opening
    moves the lower half of the grid down and the upper half up by half of it, and the band offset moves the grid on
    the axis of the potential at the atom. The background is a constant density of states, not counted in the band
    edges. Each spin holds half of the states, split by the spin splitting. At an electronic temperature the states
    fill with the Fermi-Dirac function (thermal_widths), and charges and energies count from the neutral atom at zero
    temperature. The electrons in the conduction states of an excited state are a charge of their own width, one
    learned width per element (conduction_extent). With excitation_opening, the band opening of an excited atom grows
    with the holes and the electrons that it holds, by one learned number per element (excitation_opening).
    """

    def __init__(self, num_scalars, num_vectors, num_layers, num_elements, num_sources, energy_range=ENERGY_RANGE,
                 smearing_width=RESOLUTION, width=64, max_l=1, completion_max_l=1, spin_polarized=False,
                 vector_layers=None, excitation_opening=False):
        super().__init__()
        # linear maps of every layer, summed
        self.mixer_scalar = nn.Parameter(torch.randn(num_layers*num_scalars, num_scalars))
        self.mixer_vector = nn.Parameter(torch.randn(
            (num_layers if vector_layers is None else vector_layers)*num_vectors, num_vectors))
        self.max_l, self.completion_max_l = int(max_l), int(completion_max_l)
        self.vector_width = min(16, max(4, num_vectors))
        self.num_sources = num_sources
        self.chemical_scalar = nn.Linear(num_scalars, width)
        self.chemical_vector = nn.Linear(num_vectors, self.vector_width, bias=False)
        self.shared = nn.Sequential(nn.Linear(width+self.vector_width, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU())
        self.bias_readout = nn.Linear(width, 1)
        self.d0_readout = nn.Linear(width, self.max_l*self.vector_width)
        self.dd_dE_readout = nn.Linear(width, self.max_l)
        half = int(round(energy_range/smearing_width))
        centers = (torch.arange(-half, half)+.5)*smearing_width
        self.dos_width = float(centers[1]-centers[0])
        self.register_buffer('dos_centers', centers)
        self.register_buffer('dos_sides', torch.sign(centers))
        self.dos_readout = nn.Linear(width, len(centers))
        self.species_bias = nn.Parameter(torch.zeros(num_elements))
        self.species_band_offset = nn.Parameter(torch.zeros(num_elements))
        self.band_offset_readout = nn.Linear(width, 1, bias=False)
        self.species_band_opening = nn.Parameter(torch.zeros(num_elements))
        self.band_opening_readout = nn.Linear(width, 1, bias=False)
        self.background_readout = nn.Linear(width, 1)
        self.species_conduction_width = nn.Parameter(torch.zeros(num_elements))
        if excitation_opening:
            self.species_excitation_opening = nn.Parameter(torch.zeros(num_elements))
        self.spin_polarized = bool(spin_polarized)
        if self.spin_polarized:
            self.species_spin_splitting = nn.Parameter(torch.zeros(num_elements))
            self.spin_splitting_readout = nn.Linear(width, 1, bias=False)
            nn.init.zeros_(self.spin_splitting_readout.weight)
        self.species_source = nn.Parameter(torch.zeros(num_elements, num_sources))
        self.local_source_scalar = nn.Linear(width, num_sources, bias=False)
        self.local_source_vectors = nn.ModuleList(nn.Linear(self.vector_width, num_sources, bias=False)
                                                  for _ in range(self.completion_max_l))
        for layer in (self.bias_readout, self.d0_readout, self.dd_dE_readout, self.dos_readout,
                      self.band_offset_readout, self.band_opening_readout, self.background_readout,
                      self.local_source_scalar, *self.local_source_vectors):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.constant_(self.dos_readout.bias, math.log(math.expm1(DOS_START)))
        nn.init.constant_(self.background_readout.bias, BACKGROUND_START/BACKGROUND_SCALE)
        self.register_buffer('scalar_unit', torch.ones(num_scalars))
        self.register_buffer('vector_unit', torch.ones(num_vectors))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # weights saved before the model had its excitation opening: the opening starts from zero
        name = prefix+'species_excitation_opening'
        if hasattr(self, 'species_excitation_opening') and name not in state_dict:
            state_dict[name] = torch.zeros_like(self.species_excitation_opening)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def mix(self, scalars, vectors):
        return (scalars@self.mixer_scalar/math.sqrt(self.mixer_scalar.shape[1]),
                torch.einsum('...kc,kd->...dc', vectors, self.mixer_vector)/math.sqrt(self.mixer_vector.shape[1]))

    def features(self, scalars, vectors):
        scalars, vectors = self.mix(scalars, vectors)
        chemical = self.chemical_scalar(torch.asinh(scalars)/self.scalar_unit)
        vector = vector_asinh(vectors/self.vector_unit[:, None])
        return chemical, self.chemical_vector(vector.transpose(-1, -2)).transpose(-1, -2)

    def hidden(self, chemical, vector):
        return self.shared(torch.cat((chemical, torch.asinh(vector.square().sum(-1))), -1))

    def states(self, hidden, attrs):
        return F.softplus(self.dos_readout(hidden))

    def forward(self, chemical, vector, attrs, mask):
        return self.read(self.hidden(chemical, vector), vector, attrs, mask)

    def read(self, hidden, vector, attrs, mask):
        bias = (attrs@self.species_bias+self.bias_readout(hidden)[..., 0])*mask
        dd_dE = positive(self.dd_dE_readout(hidden))*mask[..., None]
        coefficients = self.states(hidden, attrs)*mask[..., None]
        band_offset = (attrs@self.species_band_offset+self.band_offset_readout(hidden)[..., 0])*mask
        band_opening = (attrs@self.species_band_opening+self.band_opening_readout(hidden)[..., 0])*mask
        background = torch.sqrt(DOS_FLOOR**2+(BACKGROUND_SCALE*self.background_readout(hidden)[..., 0]).square())*mask
        harmonics = vector_harmonics(vector, max(self.max_l, self.completion_max_l))
        gates = self.d0_readout(hidden).reshape(*hidden.shape[:-1], self.max_l, vector.shape[-2])
        d0 = [torch.einsum('bnv,bnvc->bnc', gates[..., l-1, :], harmonics[..., l*l-1:(l+1)**2-1])
              for l in range(1, self.max_l+1)]
        d0 = torch.cat(d0, -1)/math.sqrt(vector.shape[-2]) if d0 else bias.new_zeros(*bias.shape, 0)
        amplitudes = [attrs@self.species_source+self.local_source_scalar(hidden)]
        for l, layer in enumerate(self.local_source_vectors, 1):
            amplitudes.append(layer(harmonics[..., l*l-1:(l+1)**2-1].transpose(-1, -2)).transpose(-1, -2).flatten(-2))
        splitting = None
        if self.spin_polarized:
            splitting = (attrs@self.species_spin_splitting+self.spin_splitting_readout(hidden)[..., 0])*mask
        return (bias, dd_dE, coefficients, d0*mask[..., None], torch.cat(amplitudes, -1)*mask[..., None],
                band_offset, band_opening, splitting, background)

    def origin(self, bias, band_offset):
        """Neutral level of every atom on its energy grid."""
        return band_offset-bias

    def places(self, level, opening):
        """Level of every atom from each of its energies, (..., atoms, energies)."""
        return level[..., None]-.5*opening[..., None]*self.dos_sides-self.dos_centers

    def spin_states(self, band, place, splitting):
        """States of both spins side by side, (..., atoms, 2 energies)."""
        if splitting is None:
            return band, place
        half = .5*splitting[..., None]
        return .5*torch.cat((band, band), -1), torch.cat((place-half, place+half), -1)

    def charge(self, coefficients, level, opening, background, origin=None, splitting=None, reach=None, thermal=None):
        """Charge of every atom, its states from origin to level, and its density of states at level. With reach, of
        its states within reach (eV) of origin only; a state leaves this range as a Gaussian step as wide as the
        states. With thermal (thermal_widths), the states fill with the Fermi-Dirac function at an electronic
        temperature, from the neutral atom at zero temperature."""
        w = self.dos_width
        origin = torch.zeros_like(level) if origin is None else origin
        if splitting is not None:
            half = .5*splitting
            up = self.charge(coefficients, level-half, opening, background, origin-half, reach=reach, thermal=thermal)
            down = self.charge(coefficients, level+half, opening, background, origin+half, reach=reach,
                               thermal=thermal)
            return .5*(up[0]+down[0]), .5*(up[1]+down[1])
        x0 = self.places(origin, opening)/w
        if reach is not None:
            coefficients = coefficients*gaussian_step(reach/w-x0.abs())
        filled, density, _ = thermal_fill(self.places(level, opening), w, thermal)
        dq = (coefficients*(filled-gaussian_step(x0))).sum(-1)*w+background*(level-origin)
        return dq, (coefficients*density).sum(-1)+background

    def conduction(self, coefficients, level, opening, partition, thermal=None):
        """Electrons of the conduction states of every atom at level: its states below partition, those its ground
        state leaves empty, with a floor of DOS_FLOOR from partition."""
        w = self.dos_width
        states = coefficients*gaussian_step(self.places(partition, opening)/w)
        return ((states*thermal_fill(-self.places(level, opening), w, thermal)[0]).sum(-1)*w
                + DOS_FLOOR*(partition-level))

    def promotion(self, coefficients, opening, background, origin, ground, mask, splitting=None, reach=None,
                  thermal=None, skipped=None, spins=None):
        """The electrons of a state that have a Fermi level of their own: the function occupied(delta, side, atoms) of
        the levels delta of all atoms, or of the first ones, gives their number, their density of states and the
        integral of the number over the level. In an excited state they fill the conduction states, those that the
        ground state, whose levels are ground, leaves empty. In a cell of a fixed total moment they are those of the
        spin up: spins = (up, moment, total) holds its bands, the moment of every neutral atom (SpinResponse), half of
        which either spin has given or taken, and the electrons (cells, 1) of the spin up in all, beyond half of those
        of the neutral atoms, NaN where the total moment is free. Side 0 gives them at the level of the other
        electrons, side 1 at their own.

        A higher state skips levels, skipped (cells, 2) of them below and above the Fermi level: these keep the
        electrons of the ground state, and the holes and the electrons go to the next levels. With a fixed total
        moment, the last electron of the spin up goes to a higher level of its spin and the first hole of the spin
        down to a lower one."""
        w, middle, sides = self.dos_width, ground+origin, (coefficients, coefficients)
        aligned = torch.zeros_like(ground[:, :1], dtype=torch.bool)
        if spins is not None:
            up, moment, total = spins
            aligned = ~total.isnan()
            sides = [torch.where(aligned[..., None], x, coefficients) for x in (coefficients-up, up)]

        def places(level):
            return self.spin_states(coefficients, self.places(level, opening), splitting)[1]/w
        neutral = places(origin)
        within = 1. if reach is None else gaussian_step(reach/w-neutral.abs())

        def site(side, first, last):
            """What the electrons of a side fill: the states above the level last, or all of the spin up without those
            that lie between first and last, the floor of their density of states, and their number and its integral
            at the neutral level."""
            bands = self.spin_states(sides[side], neutral, splitting)[0]*within
            states, floor = bands*gaussian_step(places(last)), torch.full_like(last, DOS_FLOOR)
            number = DOS_FLOOR*(last-origin)
            if spins is not None:
                moved = up*within+states-bands*gaussian_step(places(first))
                states = torch.where(aligned[..., None], moved, states)
                floor = torch.where(aligned, .5*background, floor)
                number = torch.where(aligned, .5*moment-(moved*gaussian_step(-neutral)).sum(-1)*w, number)
            return states, floor, number, (states*thermal_fill(-neutral*w, w, thermal)[2]).sum(-1)*w**2

        def filled(delta, states, floor, number, integral, start):
            empty, density, ramp = thermal_fill(-(start*w+delta[..., None]), w, thermal)
            return ((states*empty).sum(-1)*w+number-floor*delta, (states*density).sum(-1)+floor,
                    integral-(states*ramp).sum(-1)*w**2+(number-.5*floor*delta)*delta)

        filling = [site(side, middle, middle) for side in (0, 1)]
        if skipped is not None:
            # A level holds two electrons, or one of a spin that has a Fermi level of its own. Levels are counted from
            # the Fermi level of the ground state. With a fixed total moment the last electron of the spin up is the
            # (1-beyond)-th above it and the first hole of the spin down the (1-beyond)-th below it: these come first
            pair, beyond = 2.-1.*aligned, 0.
            if spins is not None:
                beyond = aligned*((filled(ground, *filling[1], neutral)[0]*mask).sum(-1, keepdim=True)
                                  - total.nan_to_num()+1.)
            for side, sign in enumerate((1, -1)):
                passed = skipped[:, side:side+1]
                first, last = (sign*mask[..., None]*self.edges(
                    sides[side], middle, opening, mask, torch.cat((0.*passed, passed), 1)-beyond, pair, -sign,
                    splitting)[:, None]).unbind(-1)
                first = aligned*first
                last = torch.where(passed > 0., last, first)
                states, floor, number, integral = site(side, middle+first, middle+last)
                more, _, rest = (new-old for new, old in zip(
                    filled(ground+first, states, floor, number, integral, neutral),
                    filled(ground+first, *filling[side], neutral)))
                filling[side] = states, floor, number-more, integral-rest+more*(ground+first)

        def occupied(delta, side=0, atoms=None):
            return filled(delta, *(x[:, :atoms] for x in (*filling[side], neutral)))
        return occupied

    def closed(self, bands, shells=1.):
        """The bands (..., energies) with closed shells at the lowest and at the highest energy, which the level of no
        state passes."""
        ends = torch.zeros_like(self.dos_centers)
        ends[[0, -1]] = shells*CLOSED_SHELL/self.dos_width
        return bands+ends

    def edges(self, coefficients, level, opening, mask, skipped, pair, direction, splitting=None):
        """Distances (cells, n) from level, up (direction 1) or down (-1), to the edges between the first skipped
        (cells, n) levels of a cell and the next one: halfway between the middles of the last level skipped and of the
        next. pair electrons fill a level, and its middle is where half of them are passed, smooth in the states."""
        steps = len(self.dos_centers)-1
        taken = self.electrons(coefficients, level, opening, torch.zeros_like(level), steps, splitting)*mask[..., None]
        passed = ((taken if direction > 0 else -taken.flip(-1)).sum(1)/pair)[:, None]-skipped[..., None]
        ahead = 1.-.5*(gaussian_step((passed-.5)/LEVEL_WIDTH)+gaussian_step((passed+.5)/LEVEL_WIDTH))
        return self.dos_width*(ahead.sum(-1)-steps-.5)

    def conduction_extent(self, attrs, width):
        """What the squared width (A^2) of the charge of the conduction states of every atom has above width^2, that
        of its other charges: a Gaussian between one and two widths wide, by its element."""
        return 3.*width**2*torch.sigmoid(attrs@self.species_conduction_width)

    def excitation_opening(self, attrs):
        """What every carrier of an excited atom, a hole of its valence states or an electron of its conduction
        states, adds to its band opening (V/e), by its element: EXCITATION_OPENING times the number of the element
        where that is positive and nothing where it is negative, rounded over EXCITATION_ONSET. It is never
        negative, so that the energy stays convex, and nearly zero at the start, 0.04 V/e: a model starts with the
        bands of its ground state. None for a model without one: its excited states keep the bands of its ground
        state."""
        if not hasattr(self, 'species_excitation_opening'):
            return None
        return EXCITATION_OPENING*EXCITATION_ONSET*F.softplus(attrs@self.species_excitation_opening/EXCITATION_ONSET)

    def moments(self, coefficients, level, opening, background, splitting, thermal=None, excitation=None):
        """Magnetic moment of every atom (Bohr magnetons). With excitation = (partition, gap), of the excited state
        whose conduction states fill to level - gap, gap (cells, atoms)."""
        half = .5*splitting
        moment = .5*(self.charge(coefficients, level+half, opening, background, thermal=thermal)[0]
                     - self.charge(coefficients, level-half, opening, background, thermal=thermal)[0])
        if excitation is None:
            return moment
        partition, gap = excitation

        def refilled(shift):
            return (self.conduction(coefficients, level+shift, opening, partition+shift, thermal)
                    - self.conduction(coefficients, level+shift-gap, opening, partition+shift, thermal))
        return moment+.5*(refilled(half)-refilled(-half))

    def energy(self, coefficients, level, origin, opening, background, splitting=None, reach=None, thermal=None):
        """Integral of the charge over the level, from origin to level. With thermal, from the states at zero
        temperature: it holds the free energy the electronic temperature takes from the states, exact for the
        Fermi-Dirac function (thermal_widths), and the Sommerfeld term of the background, -pi^2 (k_B T)^2 g/6."""
        if splitting is not None:
            half = .5*splitting
            return .5*(self.energy(coefficients, level+half, origin+half, opening, background, reach=reach,
                                   thermal=thermal)
                       + self.energy(coefficients, level-half, origin-half, opening, background, reach=reach,
                                     thermal=thermal))
        w = self.dos_width
        x0, span = self.places(origin, opening)/w, level-origin
        if reach is not None:
            coefficients = coefficients*gaussian_step(reach/w-x0.abs())
        ramp, (filled, _, start) = thermal_fill(self.places(level, opening), w, thermal)[2], thermal_fill(x0, 1.)
        energy = (coefficients*(w*(ramp-start)-span[..., None]*filled)).sum(-1)*w \
            + .5*background*span.square()
        if thermal is None:
            return energy
        widths, weights = thermal
        return energy+.25*background*((widths.square()*weights).sum(-1, keepdim=True)-w*w)

    def electrons(self, coefficients, level, opening, background, steps, splitting=None):
        """Electrons every atom takes up when the Fermi level rises by k energy spacings, k = -steps to steps."""
        band, place = self.spin_states(coefficients, self.places(level, opening), splitting)
        moves = torch.arange(-steps, steps+1, device=level.device)
        passed = passed_states(band, place, self.dos_width, 2*band.shape[-1]//len(self.dos_centers))(moves)[0]
        return background[..., None]*moves*self.dos_width-passed.flip(-1)

    def band_gap(self, coefficients, level, opening, mask, count, splitting=None, tolerance=1.e-10):
        """The parts of the band gap below and above the Fermi level: the distances at which the band states of every
        cell hold count (cells,) holes below and count electrons above it.

        Newton steps inside a bracket find both, and one differentiable step at the root gives the derivatives.
        """
        w, top = self.dos_width, float(self.dos_centers[-1])
        band, place = self.spin_states(coefficients, self.places(level, opening), splitting)
        runs = 2*band.shape[-1]//len(self.dos_centers)
        tolerance = max(tolerance, 16.*torch.finfo(level.dtype).eps*top)
        direction = torch.tensor([1., -1.], dtype=level.dtype, device=level.device)
        target, floor = count[:, None].expand(-1, 2), count/w

        def held(read, distance):
            passed, states = ((x*mask[..., None]).sum(1) for x in read((direction*distance/w)[:, None]))
            return direction*passed-target, states
        with torch.no_grad():
            fixed = passed_states(band, place, w, runs)
            low, high = torch.zeros_like(target), torch.full_like(target, top)
            reached = held(fixed, high)[0] >= 0.
            distance = torch.where(reached, .5*high, high)
            for _ in range(200):
                value, slope = held(fixed, distance)
                low, high = torch.where(value < 0., distance, low), torch.where(value < 0., high, distance)
                step = distance-value/slope
                inside = (step >= low) & (step <= high)
                step = torch.where(reached, torch.where(inside, step, .5*(low+high)), distance)
                converged = float((step-distance).abs().max()) < tolerance
                distance = step
                if converged:
                    break
            slope = torch.maximum(held(fixed, distance)[1], floor[:, None])
        value = held(passed_states(band, place, w, runs), distance)[0]
        # a part beyond the energy range stays there, with the derivative asking for the missing states
        value = value-torch.where(reached, 0., value.detach())
        parts = distance-value/slope
        return parts[:, 0], parts[:, 1]
