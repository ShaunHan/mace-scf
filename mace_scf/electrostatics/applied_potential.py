"""What is applied to a slab, an external field and a sheet of counter charge: in the Fourier space of PotentialResponse
(Slabs) and in the models of atomic charges and dipoles (AppliedPotential)."""
import logging
import math

import ase.io
import numpy as np
import torch
from graph_longrange.utils import FIELD_CONSTANT
from mace.tools.scatter import scatter_sum

# Gaussian tails below exp(-TAIL) are dropped from the sums of the counter charge
TAIL = 36.
# form factors of the neutral atoms, P_Z(k)/K on a uniform grid in k (1/A)
FORM_FACTOR_SPACING, FORM_FACTOR_MAXIMUM = .01, 40.
FORM_FACTOR_GRID = np.arange(0., FORM_FACTOR_MAXIMUM+.5*FORM_FACTOR_SPACING, FORM_FACTOR_SPACING)

# what the calculators read from the info of a slab, apart from its external field
SLAB_KEYS = ('total_charge', 'counter_charge', 'counter_charge_width', 'counter_charge_fraction',
             'dipole_correction_fraction')


class Slabs:
    """The slabs of a batch, with their external field and their Gaussian sheet of counter charge. Bulk cells, wires,
    molecules and clusters have neither."""

    def __init__(self, model, data, positions):
        self.cell = data['cell'].reshape(-1, 3, 3)
        self.volume = torch.linalg.det(self.cell).abs()
        pbc = data['pbc'].reshape(-1, 3).bool()
        self.slab = pbc.sum(-1) == 2
        self.axes = (~pbc).long().argmax(-1)
        rows = torch.arange(len(self.cell), device=positions.device)
        normal = torch.linalg.cross(self.cell[rows, (self.axes+1) % 3], self.cell[rows, (self.axes+2) % 3])
        normal = normal*torch.sign((self.cell[rows, self.axes]*normal).sum(-1, keepdim=True))
        self.normal = normal/torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
        self.length = (self.cell[rows, self.axes]*self.normal).sum(-1)
        self.slab_factor = FIELD_CONSTANT/self.volume*self.slab
        self.external = data['external_field'].reshape(-1, 3)
        self.field = (self.external*self.normal).sum(-1)
        if bool(((self.external-self.field[:, None]*self.normal).abs().amax(-1) > 1.e-10).any()
                or ((self.field != 0) & ~self.slab).any()):
            raise ValueError('An applied field must be normal to a slab')
        # the dipole correction plane; the slab is centred half a cell from it
        self.branch = data['dipole_correction_fraction'].reshape(-1).remainder(1.)
        self.branch_center = (self.branch+.5).remainder(1.)*self.slab
        self.origin = self.branch_center[:, None]*self.cell[rows, self.axes]*self.slab[:, None]
        # vacuum level of the neutral atoms in the zero-mean potential of periodic DFT; an isolated system has the
        # potential of the vacuum as its zero
        elements = scatter_sum(data['node_attrs'], data['batch'], dim=0, dim_size=len(self.cell))
        self.vacuum_reference = elements@model.vacuum_reference_integrals/self.volume*(pbc.sum(-1) >= 2)
        self.counter_charge_sheet(model, data, positions)

    def counter_charge_sheet(self, model, data, positions):
        """Gaussian sheet of charge Q_cc parallel to the slab, with its self and neutral atom energies."""
        n, zero = len(self.volume), self.volume.new_zeros(len(self.volume))
        self.counter_charge = data['counter_charge'].reshape(-1).to(zero)
        width = data['counter_charge_width'].reshape(-1).to(zero)
        present = (width > 0) & self.slab
        if bool(((self.counter_charge != 0) & ~present).any()):
            raise ValueError('A counter charge needs a slab and a counter_charge_width')
        width = torch.where(present, width, 1.)
        rows = torch.arange(n, device=zero.device)
        self.counter_center = data['counter_charge_fraction'].reshape(-1)[:, None]*self.cell[rows, self.axes]
        c = ((self.counter_center*self.normal).sum(-1)/self.length-self.branch_center+.5).remainder(1.)-.5
        shift = (c[:, None]+torch.arange(-2., 3., device=zero.device))*self.length[:, None]
        a = (-.5*self.length[:, None]-shift)/width[:, None]
        b = (.5*self.length[:, None]-shift)/width[:, None]
        unit = (.5*shift*(torch.erf(b/math.sqrt(2))-torch.erf(a/math.sqrt(2)))
                + width[:, None]/math.sqrt(2*math.pi)*(torch.exp(-.5*a.square())-torch.exp(-.5*b.square()))).sum(-1)
        self.counter_moment = self.counter_charge*unit*present
        self.counter_width, self.counter_present = width, present
        species, energy = data['node_attrs'].argmax(-1), zero.clone()
        table = model.neutral_atom_form_factors
        # in constant potential MD the sheet stands for ions and acts through electrostatics only
        overlap = model.counter_charge_overlap
        for i in torch.nonzero(present).flatten().tolist():
            sigma = float(width[i])
            atoms = data['batch'] == i
            rows = table[species[atoms].unique()]
            covered = FORM_FACTOR_SPACING*(rows.shape[-1]-1-(rows != 0).flip(-1).int().argmax(-1))
            if overlap and (bool((rows[:, 0] == 0).any()) or bool((covered < math.sqrt(2*TAIL)/sigma).any())):
                raise ValueError('A counter charge needs the neutral atoms of every element: train on frames '
                                 'with fourier_proto_potential')
            m = torch.arange(1, int(math.sqrt(2*TAIL)/sigma*float(self.length[i])/(2*math.pi))+2,
                             device=zero.device).to(zero)
            waves = (2*math.pi*m/self.length[i])[:, None]*self.normal[i]
            k2 = waves.square().sum(-1)
            # the self energy and the overlap -Q_cc <phi_neutral>, over the +k half of the modes
            energy[i] = FIELD_CONSTANT*self.counter_charge[i].square()/self.volume[i]*(torch.exp(-sigma**2*k2)/k2).sum()
            if not overlap:
                continue
            coordinate = (k2.sqrt()/FORM_FACTOR_SPACING).clamp_max(table.shape[-1]-1.001)
            left = coordinate.long()
            form = (table[:, left]*(left+1-coordinate)+table[:, left+1]*(coordinate-left))[species[atoms]]
            cosine = torch.cos((positions[atoms]-self.counter_center[i])@waves.T)
            energy[i] = energy[i]-2*FIELD_CONSTANT*self.counter_charge[i]/self.volume[i]*(
                torch.exp(-.5*sigma**2*k2)*(form*cosine).sum(0)).sum()
        self.sheet_energy = energy


class AppliedPotential(torch.nn.Module):
    """External field and counter charge of slabs for the models of atomic charges and dipoles (LocalCharges,
    LocalSplitCharges, FixedChargeBaselinedMACE, MACEQEq, FixedPoint), as PotentialResponse has them: a field F adds the
    energy -P.F, and the sheet of counter charge acts on the charges and the neutral atoms of the slab, whose charge
    comes from a reservoir of electrons at the Fermi level. The level starts at the mean of the training frames."""

    counter_charge_overlap = True

    def __init__(self, num_elements, widths, fermi_level_offset=0.):
        super().__init__()
        self.fermi_level_offset = torch.nn.Parameter(torch.tensor(float(fermi_level_offset)))
        self.register_buffer('widths', torch.tensor(widths, dtype=torch.get_default_dtype()))
        self.register_buffer('vacuum_reference_integrals', torch.zeros(num_elements))
        self.register_buffer('neutral_atom_form_factors', torch.zeros(num_elements, len(FORM_FACTOR_GRID)))

    def forward(self, data):
        """Applied potential at every atom over Gaussians of the widths, with its gradient, as (atoms, widths, 4), and
        the energy of the sheets, as (graphs)."""
        space, batch = Slabs(self, data, data['positions']), data['batch']
        # the models take their dipoles from the corner of the cell
        moment = space.counter_moment+space.counter_charge*(space.origin*space.normal).sum(-1)
        slope = (space.slab_factor*moment-space.field)[batch]
        z, center = ((x*n).sum(-1) for x, n in ((data['positions'], space.normal[batch]),
                                                (space.counter_center, space.normal)))
        modes = int(math.sqrt(2*TAIL)*float((space.length/space.counter_width).max())/(2*math.pi))+1
        k = 2*math.pi*torch.arange(1, modes+1, device=z.device)/space.length[:, None]
        spread = space.counter_width[:, None, None].square()+self.widths.square()
        wave = (2*FIELD_CONSTANT*space.counter_charge/space.volume)[:, None, None]*torch.exp(
            -.5*k[..., None].square()*spread)/k[..., None].square()
        phase = (k[batch]*(z-center[batch])[:, None])[..., None]
        value = (wave[batch]*phase.cos()).sum(1)+(slope*z)[:, None]
        gradient = slope[:, None]-(wave[batch]*k[batch][..., None]*phase.sin()).sum(1)
        potential = torch.cat((value[..., None], gradient[..., None]*space.normal[batch][:, None]), -1)
        level = self.fermi_level_offset+space.vacuum_reference
        return potential, (space.sheet_energy+.5*space.slab_factor*moment.square()-space.field*moment
                           - level*data['total_charge'].reshape(-1))

    def energy(self, data, multipoles):
        """Energy of the charges and dipoles (l = 1 in the order y, z, x) of the atoms in the applied potential, with
        that of the sheets."""
        potential, energy = self(data)
        work = (multipoles*potential[:, 0, [0, 2, 3, 1][:multipoles.shape[1]]]).sum(-1)
        return energy+scatter_sum(work, data['batch'], dim=-1, dim_size=len(energy))


def fit_neutral_atoms(frames):
    """phi_Z(k) of every element, a sum of Gaussians fitted to the proto potentials, the potentials of the superposed
    neutral atoms, of frames (cell, positions, numbers, proto modes). phi_Z(0) is the potential integral of the atom."""
    chosen, seen = [], {}
    for cell, positions, numbers, proto in frames:
        numbers = np.asarray(numbers, int)
        if len(chosen) < 32 or any(seen.get(int(z), 0) < 4 for z in numbers):
            chosen.append((np.asarray(cell, float), np.asarray(positions, float), numbers, np.asarray(proto, float)))
            for z in set(numbers.tolist()):
                seen[z] = seen.get(z, 0)+1
    if not chosen:
        raise ValueError('No frame carries fourier_proto_potential')
    elements = sorted(seen)
    bandwidth = min(np.pi*(n-1)/np.linalg.norm(a) for cell, *_, proto in chosen for n, a in zip(proto.shape[1:], cell))
    # from the resolution of the grids to the size of the largest atoms
    widths = np.geomspace(.7/bandwidth, 4., 16)
    size = len(elements)*len(widths)
    gram, rhs, square = np.zeros((size, size)), np.zeros(size), 0.
    for cell, positions, numbers, proto in chosen:
        shape = proto.shape[1:]
        modes = np.stack(np.meshgrid(*[np.rint(np.fft.fftfreq(n)*n) for n in shape], indexing='ij'), -1).reshape(-1, 3)
        waves = 2*np.pi*modes@np.linalg.inv(cell).T
        k2 = np.square(waves).sum(-1)
        use = (k2 > 0) & (k2 <= bandwidth**2)
        if not use.any():
            continue
        values = (proto[0]+1j*proto[1]).reshape(-1)[use]/np.prod(shape)
        structure = np.stack([np.exp(-1j*waves[use]@positions[numbers == z].T).sum(-1) for z in elements], -1)
        radial = np.exp(-.5*k2[use, None]*widths**2)
        design = (structure[:, :, None]*radial[:, None, :]).reshape(len(values), -1)/abs(np.linalg.det(cell))
        a, b = np.concatenate([design.real, design.imag]), np.concatenate([values.real, values.imag])
        gram += a.T@a
        rhs += a.T@b
        square += b@b
    weight = 1.e-4*np.sqrt(np.diag(gram)).mean()
    solution = np.linalg.solve(gram+weight**2*np.eye(size), rhs)
    residual = float(np.sqrt(max(square-2*solution@rhs+solution@gram@solution, 0.)/square))
    if residual > 1.e-2:
        raise ValueError(f'fourier_proto_potential does not match the atoms of its frames (residual {residual:.2g})')
    coefficients = solution.reshape(len(elements), len(widths))
    integrals = dict(zip(elements, coefficients.sum(1).tolist()))
    rows = dict(zip(elements, coefficients@np.exp(-.5*FORM_FACTOR_GRID[None]**2*widths[:, None]**2)/FIELD_CONSTANT))
    logging.info(f'Neutral atoms of {elements} from {len(chosen)} proto potentials (residual {residual:.1e}), '
                 f'potential integrals {[round(integrals[z], 2) for z in elements]} eV A^3')
    return integrals, rows


def initialize_levels(model, atomic_numbers, args, dataset):
    """Neutral atoms and Fermi level offset of a model from its training frames. The potential integrals of the neutral
    atoms are fitted to the proto potentials (fourier_proto_potential), or without them to the Fermi level and vacuum
    potential labels."""
    key = next(iter(args.heads.values()))['info_keys'].get('fourier_proto_potential')
    frames = []
    if key is not None:
        for atoms in ase.io.iread(args.train_file, index=':'):
            if key in atoms.info:
                frames.append((atoms.cell.array, atoms.positions, atoms.numbers, atoms.info[key]))
            if len(frames) >= 64:
                break
    if not frames and any(float(data.counter_charge) != 0. for data in dataset):
        raise ValueError('Frames with a counter charge need the neutral atoms of every element: give the proto '
                         'potentials of the training frames as fourier_proto_potential in info_keys')
    fermi, vacuum = [], []
    for data in dataset:
        # a molecule or a wire has the potential of the vacuum as its zero, no potential integrals of its atoms
        slab_or_bulk = float(data.pbc.reshape(-1).sum() >= 2)
        volume = abs(float(torch.linalg.det(data.cell.reshape(3, 3).double())))
        density = (slab_or_bulk*data.node_attrs.sum(0).double()/volume).tolist()
        if float(data.fermi_level_weight) > 0.:
            fermi.append((density, float(data.fermi_level)))
        if float(data.vacuum_potential_weight) > 0.:
            vacuum.append((density, float(data.vacuum_potential)))
    # an offset set by hand is kept
    offset = float(model.fermi_level_offset)
    computed = abs(offset-np.mean([label for _, label in fermi])) < 1.e-6 if fermi else offset == 0.
    with torch.no_grad():
        if frames:
            integrals, rows = fit_neutral_atoms(frames)
            for i, z in enumerate(atomic_numbers):
                model.vacuum_reference_integrals[i] = -integrals.get(z, 0.)
                if z in rows:
                    model.neutral_atom_form_factors[i] = torch.as_tensor(rows[z])
            if computed and fermi:
                reference = float(np.mean([np.dot(density, model.vacuum_reference_integrals.tolist())
                                           for density, _ in fermi]))
                model.fermi_level_offset.fill_(float(np.mean([label for _, label in fermi]))-reference)
                logging.info(f'Fermi level offset {float(model.fermi_level_offset):.4f} V: the mean label '
                             f'{np.mean([label for _, label in fermi]):.4f} less the mean vacuum reference '
                             f'{reference:.4f} V')
        elif fermi or vacuum:
            offset = float(model.fermi_level_offset)
            a = np.array([[float(computed), *density] for density, _ in fermi]+[[0., *density] for density, _ in vacuum])
            b = np.array([label-(0. if computed else offset) for _, label in fermi]+[label for _, label in vacuum])
            solution = np.linalg.lstsq(a, b, rcond=None)[0]
            model.vacuum_reference_integrals.copy_(torch.as_tensor(solution[1:]))
            if computed:
                model.fermi_level_offset.fill_(float(solution[0]))
            logging.info(f'No proto potentials: potential integrals of the neutral atoms of '
                         f'{atomic_numbers} fitted to {len(fermi)} Fermi level and {len(vacuum)} vacuum '
                         f'potential labels, {[round(float(x), 2) for x in solution[1:]]} V A^3, Fermi level offset '
                         f'{float(model.fermi_level_offset):.4f} V; they stay fixed in the training')


class LevelConstants:
    """The level constants of a model, its Fermi level offset and the potential integrals of its atoms, in a training
    stage without a Fermi level loss: after every epoch the least-squares constants of the Fermi and vacuum labels of the
    training frames, which cost no gradient. A stage that trains the vacuum potential keeps the integrals."""

    def __init__(self, model, loss_fn):
        self.model, self.equations = getattr(model, 'module', model), None
        terms = set(getattr(loss_fn, 'loss_fns', ()))
        self.active = hasattr(self.model, 'vacuum_reference_integrals') and not terms & {
            'fermi_level', 'fermi_level_per_atom'}
        self.integrals = 'vacuum_potential' not in terms

    @torch.no_grad()
    def add(self, batch, output):
        """Adds the normal equations of a batch: a Fermi label sees the offset and the potential integrals of the elements
        over the volume, a vacuum label the integrals alone."""
        if not self.active:
            return
        cell, elements = batch.cell.reshape(-1, 3, 3).double(), len(self.model.vacuum_reference_integrals)
        volume = (cell[:, 0]*torch.linalg.cross(cell[:, 1], cell[:, 2])).sum(-1).abs()
        density = scatter_sum(batch.node_attrs.double(), batch.batch, dim=0, dim_size=len(volume))/volume[:, None]
        density = density*(batch.pbc.reshape(-1, 3).sum(-1) >= 2)[:, None]
        if not self.integrals or density.shape[1] != elements:
            density = density.new_zeros(len(volume), elements)
        rows, errors = [], []
        for key, level in (('fermi_level', 1.), ('vacuum_potential', 0.)):
            if output.get(key) is not None and getattr(batch, key, None) is not None:
                known = getattr(batch, key+'_weight').reshape(-1) > 0.
                rows.append(torch.cat((torch.full_like(density[:, :1], level), density), -1)[known])
                errors.append((getattr(batch, key).reshape(-1)-output[key].detach().reshape(-1)).double()[known])
        design, error = torch.cat(rows), torch.cat(errors)
        equations = torch.cat((design.T@design, (design.T@error)[:, None]), -1).cpu()
        self.equations = equations if self.equations is None else self.equations+equations

    def reduce(self, device):
        """The equations of all ranks together."""
        if self.equations is not None:
            equations = self.equations.to(device)
            torch.distributed.all_reduce(equations)
            self.equations = equations.cpu()

    @torch.no_grad()
    def fit(self, log=False):
        """Adds the least-squares step of the errors of the epoch to the constants."""
        if self.equations is None or not float(self.equations[:, :-1].diagonal().sum()) > 0.:
            return
        model, matrix = self.model, self.equations
        step = torch.linalg.lstsq(matrix[:, :-1], matrix[:, -1:], rcond=1.e-10, driver='gelsd').solution[:, 0]
        model.fermi_level_offset += step[0].to(model.fermi_level_offset)
        model.vacuum_reference_integrals += step[1:].to(model.vacuum_reference_integrals)
        if log:
            logging.info(f'Fermi level offset {float(model.fermi_level_offset):.4f} V, potential integrals '
                         f'{[round(x, 2) for x in model.vacuum_reference_integrals.tolist()]} eV A^3: the least-squares '
                         f'constants of the Fermi and vacuum labels of the training frames, in a stage that trains no '
                         f'level')
