import mace.data
import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from mace.tools import AtomicNumberTable, torch_geometric, torch_tools

import mace_scf.data
from mace_scf.electrostatics.atomic_response import INSULATING_LEVEL_RANGE

SHE_ABSOLUTE_V = 4.44  # Trasatti's absolute SHE potential at 298.15 K, IUPAC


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

    newton_linear_solver ('direct' or 'iterative') and hybridization_solver ('dense' or 'sparse') choose how the model
    solves a frame, in place of what it was saved with: 'iterative' and 'sparse' are for frames of many atoms
    (PotentialResponse.newton_linear_solver and hybridization_solver), with the same results to a set tolerance.
    """

    implemented_properties = ['energy', 'free_energy', 'forces', 'dipole', 'charges', 'fermi_level',
                              'vacuum_potential', 'work_function', 'cell_voltage', 'she_offset',
                              'electrode_potential_she', 'valence_band_maximum', 'conduction_band_minimum',
                              'band_gap', 'magmom', 'magmoms', 'quasi_fermi_level_splitting']

    def __init__(self, model_path, device='cuda', default_dtype='float64', constant_potential=False,
                 enable_cueq=False, return_band_properties=False, insulating_atom_charge_constraint=False,
                 insulating_level_range=INSULATING_LEVEL_RANGE, info_keys=None, newton_linear_solver=None,
                 hybridization_solver=None, **kwargs):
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
                 'dipole_correction_fraction', 'external_field', 'electronic_temperature', 'excited_electrons')
        self.keyspec = mace.data.KeySpecification(info_keys={**{name: name for name in names}, **(info_keys or {})},
                                                  arrays_keys={})

    def check_state(self, atoms, tol=1e-15):
        changes = Calculator.check_state(self, atoms, tol)
        if self.atoms is not None and any(np.any(np.asarray(atoms.info.get(key)) != np.asarray(self.atoms.info.get(key)))
                                          for key in self.keyspec.info_keys.values()):
            changes.append('info')
        return changes

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        keys = self.keyspec.info_keys
        if self.atoms.pbc.sum() == 2:
            needed = ['dipole_correction_fraction']
            if self.constant_potential or self.atoms.info.get(keys['counter_charge'], 0.):
                needed += ['counter_charge_fraction', 'counter_charge_width']
            missing = [keys[name] for name in needed if keys[name] not in self.atoms.info]
            if missing:
                raise ValueError(f'A slab needs {missing} in atoms.info, as fractions along its non-periodic axis')
            axis = int(np.flatnonzero(~self.atoms.pbc)[0])
            center = (float(self.atoms.info[keys['dipole_correction_fraction']])+.5) % 1.
            if np.abs(self.atoms.get_scaled_positions(wrap=False)[:, axis]-center).max() > .5:
                raise ValueError('The atoms of a slab must lie within half a cell of the plane half a cell from '
                                 'the dipole correction plane (atoms.positions in that periodic image)')
        config = mace.data.config_from_atoms(self.atoms, key_specification=self.keyspec)
        data = mace_scf.data.ExtAtomicData.from_config(config, z_table=self.z_table, cutoff=float(self.model.r_max))
        batch = torch_geometric.batch.Batch.from_data_list([data]).to(self.device)
        output = self.model(batch.to_dict(), compute_force=True, return_band_properties=self.return_band_properties,
                            insulating_atom_charge_constraint=self.insulating_atom_charge_constraint,
                            insulating_level_range=self.insulating_level_range)
        output = {key: value.detach() if isinstance(value, torch.Tensor) else value for key, value in output.items()}
        fermi_level, vacuum_potential = float(output['fermi_level'][0]), float(output['vacuum_potential'][0])
        work_function, cell_voltage = vacuum_potential-fermi_level, float(output['cell_voltage'][0])
        self.results = {
            'energy': float(output['energy'][0]),
            'free_energy': float(output['energy'][0]),
            'forces': output['forces'].cpu().numpy(),
            'dipole': output['dipole'][0].cpu().numpy(),
            'charges': output['density_coefficients'][:, 0].cpu().numpy(),
            'fermi_level': fermi_level,
            'vacuum_potential': vacuum_potential,
            'work_function': work_function,
            'cell_voltage': cell_voltage,
            'she_offset': work_function-cell_voltage,
            'electrode_potential_she': work_function-SHE_ABSOLUTE_V,
        }
        for key in ('fourier_potential', 'k_vectors_grid_shape', 'k_vectors_mask'):
            self.results[key] = output[key].cpu().numpy()
        if self.return_band_properties:
            for key in ('valence_band_maximum', 'conduction_band_minimum', 'band_gap'):
                self.results[key] = float(output[key][0])
        if 'quasi_fermi_level_splitting' in output:
            self.results['quasi_fermi_level_splitting'] = float(output['quasi_fermi_level_splitting'][0])
        if 'magnetic_moments' in output:
            self.results['magmoms'] = output['magnetic_moments'].cpu().numpy()
            self.results['magmom'] = float(output['magnetic_moment'][0])
