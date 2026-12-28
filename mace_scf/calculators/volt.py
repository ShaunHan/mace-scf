import mace.data
import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from mace.tools import AtomicNumberTable, torch_geometric, torch_tools

import mace_scf.data
from mace_scf.electrostatics.atomic_response import INSULATING_LEVEL_RANGE
from mace_scf.electrostatics.exchange import magnetic_orders, single_turns

SHE_ABSOLUTE_V = 4.44  # Trasatti's absolute SHE potential at 298.15 K, IUPAC
# moment (Bohr magnetons) of every atom at the start of magnetic_states, large enough to split the bands of any atom
# with a moment
PARALLEL_START = 4.
# most atoms in a batch of the states of magnetic_states
BATCH_ATOMS = 256


class MACEVoltCalculator(Calculator):
    """ASE calculator of a PotentialResponse model at the total charge, counter charge and field in atoms.info.

    A slab gives the dipole correction plane and the counter charge sheet as fractions along its non-periodic axis.
    With constant_potential the counter charge acts through electrostatics only, and with
    insulating_atom_charge_constraint the states of every atom further than insulating_level_range (eV, by default
    INSULATING_LEVEL_RANGE of atomic_response) from its neutral level keep the electrons of the neutral atom.
    With return_band_properties the results also hold valence_band_maximum, conduction_band_minimum and band_gap,
    read from the states of the model at its own Fermi level. The states fill with the Fermi-Dirac function at the
    electronic temperature in atoms.info (electronic_temperature, K, zero by default), and with excited_electrons in
    atoms.info the results also hold quasi_fermi_level_splitting, dE/dX, the quasi-Fermi level of the excited
    electrons above that of the valence states; fermi_level, -dE/dQ at fixed excited electrons, lies between them.
    The band gap and the DOS of an excited state are those of its ground state, and its band edges are NaN: they have
    no Fermi level of the ground state to lie at.

    Excited states of a molecule are excited_electrons = 1 with excited_state = 1, 2, ... in atoms.info for S1, S2, ...,
    and total_magnetic_moment (Bohr magnetons) holds the total moment of the cell fixed, 2 for a triplet. states gives
    the results of several states of the same atoms in one batch.

    The moments of a magnetic model (exchange) are variables of its energy, as in DFT. They start from
    atoms.set_initial_magnetic_moments and relax to the state they lie in, whose moments get_magnetic_moments returns;
    zeros stay nonmagnetic. The next step of a trajectory starts from the moments of the last one. Atoms without
    starting moments have the state of the lowest energy that magnetic_states finds. With relax_moments = False the
    energy and the forces are those at the starting moments, numbers or vectors, and results['magnetic_forces'] holds
    the force -dE/dm (eV per Bohr magneton) on each.

    atoms.arrays['hubbard_u'] is the U - J (eV) of every atom, of a model trained with Hubbard U: 0 without +U. Without
    this array, or where it is NaN, the U of an atom follows its oxygen neighbours (HubbardU): none in a metal, that of
    the training data in an oxide and smooth between them, with the derivative in the forces.

    newton_linear_solver ('direct' or 'iterative') and hybridization_solver ('dense' or 'sparse') choose how the model
    solves a frame, in place of what it was saved with: 'iterative' and 'sparse' are for frames of many atoms
    (PotentialResponse.newton_linear_solver and hybridization_solver), with the same results to a set tolerance.
    """

    implemented_properties = ['energy', 'free_energy', 'forces', 'dipole', 'charges', 'fermi_level',
                              'vacuum_potential', 'work_function', 'cell_voltage', 'she_offset',
                              'electrode_potential_she', 'valence_band_maximum', 'conduction_band_minimum',
                              'band_gap', 'magmom', 'magmoms', 'magnetic_forces', 'quasi_fermi_level_splitting']

    def __init__(self, model_path, device='cuda', default_dtype='float64', constant_potential=False,
                 enable_cueq=False, return_band_properties=False, insulating_atom_charge_constraint=False,
                 insulating_level_range=INSULATING_LEVEL_RANGE, info_keys=None, newton_linear_solver=None,
                 hybridization_solver=None, relax_moments=True, **kwargs):
        Calculator.__init__(self, **kwargs)
        torch_tools.set_default_dtype(default_dtype)
        self.device = torch_tools.init_device(device)
        self.model = torch.load(f=model_path, map_location=self.device, weights_only=False).to(self.device)
        if enable_cueq:
            from mace_scf.utils.foundation import accelerate_backbone
            accelerate_backbone(self.model, self.device)
        self.model.counter_charge_overlap = not constant_potential
        for name, value, choices in (('newton_linear_solver', newton_linear_solver, ('direct', 'iterative')),
                                     ('hybridization_solver', hybridization_solver, ('dense', 'sparse'))):
            if value is not None:
                if value not in choices:
                    raise ValueError(f'{name} is one of {choices}, not {value}')
                setattr(self.model, name, value)
        self.model.eval().requires_grad_(False)
        self.constant_potential = constant_potential
        self.return_band_properties = bool(return_band_properties)
        self.insulating_atom_charge_constraint = bool(insulating_atom_charge_constraint)
        self.insulating_level_range = float(insulating_level_range)
        if not self.insulating_level_range > 0.:
            raise ValueError('insulating_level_range must be a positive energy (eV)')
        self.z_table = AtomicNumberTable([int(z) for z in self.model.atomic_numbers])
        names = ('total_charge', 'counter_charge', 'counter_charge_width', 'counter_charge_fraction',
                 'dipole_correction_fraction', 'external_field', 'electronic_temperature', 'excited_electrons',
                 'excited_state', 'total_magnetic_moment')
        self.magnetic = getattr(self.model, 'exchange', None) is not None
        self.hubbard = getattr(self.model, 'hubbard', None) is not None
        self.relax_moments = bool(relax_moments)
        # the starting moments of the last calculation, and those it has found
        self.last_start = self.last_moments = None
        self.keyspec = mace.data.KeySpecification(info_keys={**{name: name for name in names}, **(info_keys or {})},
                                                  arrays_keys={'hubbard_u': 'hubbard_u'} if self.hubbard else {})

    def check_state(self, atoms, tol=1e-15):
        changes = Calculator.check_state(self, atoms, tol)
        if self.atoms is not None:
            if any(np.any(np.asarray(atoms.info.get(key)) != np.asarray(self.atoms.info.get(key)))
                   for key in self.keyspec.info_keys.values()):
                changes.append('info')
            if not np.array_equal(*(x.arrays.get('hubbard_u', np.nan) for x in (atoms, self.atoms)), equal_nan=True):
                changes.append('hubbard_u')
        return changes

    def check_slab(self, atoms):
        keys = self.keyspec.info_keys
        needed = ['dipole_correction_fraction']
        if self.constant_potential or atoms.info.get(keys['counter_charge'], 0.):
            needed += ['counter_charge_fraction', 'counter_charge_width']
        missing = [keys[name] for name in needed if keys[name] not in atoms.info]
        if missing:
            raise ValueError(f'A slab needs {missing} in atoms.info, as fractions along its non-periodic axis')
        axis = int(np.flatnonzero(~atoms.pbc)[0])
        center = (float(atoms.info[keys['dipole_correction_fraction']])+.5) % 1.
        if np.abs(atoms.get_scaled_positions(wrap=False)[:, axis]-center).max() > .5:
            raise ValueError('The atoms of a slab must lie within half a cell of the plane half a cell from '
                             'the dipole correction plane (atoms.positions in that periodic image)')

    def evaluate(self, frames, moments=None, relax_moments=None):
        """The results of several frames, in one batch: from their starting moments, or from moments, one array for
        every frame."""
        batch = []
        for i, atoms in enumerate(frames):
            if atoms.pbc.sum() == 2:
                self.check_slab(atoms)
            config = mace.data.config_from_atoms(atoms, key_specification=self.keyspec)
            if self.magnetic:
                config.properties['initial_magmoms'] = (atoms.get_initial_magnetic_moments() if moments is None
                                                        else moments[i])
            if self.hubbard and 'hubbard_u' not in atoms.arrays:
                config.properties['hubbard_u'] = np.full(len(atoms), np.nan)
            batch.append(mace_scf.data.ExtAtomicData.from_config(config, z_table=self.z_table,
                                                                 cutoff=float(self.model.r_max)))
        batch = torch_geometric.batch.Batch.from_data_list(batch).to(self.device)
        output = self.model(batch.to_dict(), compute_force=True, return_band_properties=self.return_band_properties,
                            insulating_atom_charge_constraint=self.insulating_atom_charge_constraint,
                            insulating_level_range=self.insulating_level_range,
                            relax_moments=self.relax_moments if relax_moments is None else relax_moments,
                            exchange_constants=self.magnetic)
        output = {key: value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
                  for key, value in output.items()}
        ends = np.cumsum([0]+[len(atoms) for atoms in frames])
        return [self.read(output, i, slice(*ends[i:i+2])) for i in range(len(frames))]

    def read(self, output, i, atoms):
        """The results of frame i of a batch, with the atoms atoms, from the output of the model."""
        fermi_level, vacuum_potential = float(output['fermi_level'][i]), float(output['vacuum_potential'][i])
        work_function, cell_voltage = vacuum_potential-fermi_level, float(output['cell_voltage'][i])
        results = {
            'energy': float(output['energy'][i]),
            'free_energy': float(output['energy'][i]),
            'forces': output['forces'][atoms],
            'dipole': output['dipole'][i],
            'charges': output['density_coefficients'][atoms, 0],
            'fermi_level': fermi_level,
            'vacuum_potential': vacuum_potential,
            'work_function': work_function,
            'cell_voltage': cell_voltage,
            'she_offset': work_function-cell_voltage,
            'electrode_potential_she': work_function-SHE_ABSOLUTE_V,
            'k_vectors_grid_shape': output['k_vectors_grid_shape'],
        }
        for key in ('fourier_potential', 'k_vectors_mask'):
            results[key] = output[key][i:i+1]
        if self.return_band_properties:
            for key in ('valence_band_maximum', 'conduction_band_minimum', 'band_gap'):
                results[key] = float(output[key][i])
        if 'quasi_fermi_level_splitting' in output:
            results['quasi_fermi_level_splitting'] = float(output['quasi_fermi_level_splitting'][i])
        if 'magnetic_moments' in output:
            results.update(magmoms=output['magnetic_moments'][atoms], magmom=output['magnetic_moment'][i])
        if self.magnetic:
            results.update(magnetic_forces=output['magnetic_forces'][atoms],
                           relaxed_moments=output['relaxed_moments'][atoms],
                           exchange_constants=output['exchange_constants'][atoms, atoms])
        if self.hubbard:
            results['hubbard_u'] = output['hubbard_u'][atoms]
        return results

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        moments = None
        if self.magnetic and self.relax_moments:
            start = self.atoms.get_initial_magnetic_moments() if self.atoms.has('initial_magmoms') else None
            same = 'numbers' not in system_changes and np.array_equal(start, self.last_start)
            if self.last_moments is not None and same:
                moments = [self.last_moments]
            elif start is None:
                moments = [self.ground_moments(self.atoms)]
            self.last_start = start
        self.results = self.evaluate([self.atoms], moments)[0]
        if self.atoms.info.get(self.keyspec.info_keys['excited_state'], 1) > 1:
            # which levels a higher state takes can depend on the start: it is the same in every step
            self.last_moments = moments and moments[0]
        else:
            self.last_moments = self.results.get('relaxed_moments')

    def ground_moments(self, atoms):
        """The moments of the ground state of the atoms, which their states start from."""
        ground, keys = atoms.copy(), self.keyspec.info_keys
        for name in ('excited_electrons', 'excited_state', 'total_magnetic_moment'):
            ground.info.pop(keys[name], None)
        return self.magnetic_states(ground)[0]['relaxed_moments']

    def states(self, atoms, states):
        """The results of the same atoms in several states, each given by its entries of atoms.info, such as
        [{}, {'excited_electrons': 1}, {'excited_electrons': 1, 'excited_state': 2}, {'total_magnetic_moment': 2}] for
        S0, S1, S2 and T1. Atoms without starting moments start from those of the ground state."""
        moments, frames = None, []
        if self.magnetic and self.relax_moments and not atoms.has('initial_magmoms'):
            moments = [self.ground_moments(atoms)]*len(states)
        for state in states:
            frame = atoms.copy()
            frame.info.update(state)
            frames.append(frame)
        return self.evaluate(frames, moments)

    def magnetic_states(self, atoms, orders=8, tolerance=1.e-3):
        """The results of the magnetic states of the atoms by energy, the ground state first: the minima of the energy
        that the parallel moments, the nonmagnetic state and the orders (magnetic_orders) lead to, and as long as that
        lowers the energy, those that the lowest state leads to when one of its atoms turns over (single_turns). Every
        state comes once (to tolerance, Bohr magnetons, for all moments up or down)."""
        if not self.magnetic:
            raise ValueError('magnetic_states needs a model trained with exchange')

        def relaxed(starts):
            # as many at once as BATCH_ATOMS holds
            size = max(1, BATCH_ATOMS//len(atoms))
            return [result for i in range(0, len(starts), size)
                    for result in self.evaluate([atoms]*len(starts[i:i+size]), starts[i:i+size], True)]

        def distinct(results):
            states = []
            for result in sorted(results, key=lambda result: result['energy']):
                m = result['magmoms']
                if not any(min(np.abs(m-s['magmoms']).max(), np.abs(m+s['magmoms']).max()) < tolerance for s in states):
                    states.append(result)
            return states
        parallel, = relaxed([np.full(len(atoms), PARALLEL_START)])
        moments, coupling = parallel['magmoms'], parallel['exchange_constants'].toarray()
        starts = [np.abs(moments)*signs for signs in magnetic_orders(coupling, moments, orders)]
        states = distinct([parallel, *relaxed([*starts, np.zeros(len(atoms))])])
        while True:
            ground = states[0]
            turns = single_turns(ground['exchange_constants'].toarray(), ground['magmoms'], orders)
            states = distinct(states+relaxed(turns))
            if states[0]['energy'] > ground['energy']-1.e-6:
                return states
