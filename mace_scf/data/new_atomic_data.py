from typing import Optional, Sequence

import torch.utils.data

from mace.tools import (
    AtomicNumberTable,
    atomic_numbers_to_indices,
    to_one_hot,
    torch_geometric,
    voigt_to_matrix,
)

from mace.data.utils import Configuration
from mace.data import AtomicData
from scipy.constants import pi

from .neighborhood import get_neighborhood
from mace.data import KeySpecification
import numpy as np


def update_keyspec_from_kwargs(keyspec, keydict) -> KeySpecification:
    # convert command line style property_key arguments into a keyspec
    infos = [
        "energy_key",
        "stress_key",
        "virials_key",
        "dipole_key",
        "head_key",
        "fermi_level_key",
        "external_field_key",
        "polarizability_key",
    ]
    arrays = [
        "forces_key",
        "charges_key",
        "enegs_key",
        "hardness_key",
        "atomic_multipoles_key",
    ]
    info_keys = {}
    arrays_keys = {}
    for key in infos:
        if key in keydict:
            info_keys[key[:-4]] = keydict[key]
    for key in arrays:
        if key in keydict:
            arrays_keys[key[:-4]] = keydict[key]
    keyspec.update(info_keys=info_keys, arrays_keys=arrays_keys)
    return keyspec


def applied_sawtooth(cell, pbc, external_field):
    """The applied field's zero-mean sawtooth just below the dipole plane, field*L/2 in V; zero for bulk."""
    pbc = np.asarray(pbc, dtype=bool)
    if pbc.sum() != 2:
        return 0.0
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    axis = int(np.argmin(pbc))
    normal = np.cross(cell[(axis + 1) % 3], cell[(axis + 2) % 3])
    normal *= np.sign(cell[axis] @ normal) / np.linalg.norm(normal)
    return 0.5 * float(np.ravel(external_field) @ normal) * float(cell[axis] @ normal)


# A: the width of the Gaussian magnetization density of an atom, that of an open d shell, 0.28 in Ni to 0.33 in Fe.
MAGNETIZATION_WIDTH = 0.3


def atomic_moments(modes, cell, positions, width=1.0):
    """The moments (Bohr magnetons) of the atoms whose magnetization density, a Gaussian as wide as a d shell on every
    atom, lies closest to a label, the FFT modes (2, nx, ny, nz) of the magnetization density of DFT: a least-squares
    fit of the total moment and of the density smeared by width (A), the fourier_magnetization_density loss at its
    default width."""
    values = (modes[0] + 1j * modes[1]).ravel() / np.prod(modes.shape[1:]) * abs(np.linalg.det(cell))
    order = np.stack(np.meshgrid(*[np.rint(np.fft.fftfreq(n) * n) for n in modes.shape[1:]], indexing="ij"), -1)
    waves = 2 * pi * order.reshape(-1, 3) @ np.linalg.inv(cell).T
    squared = np.square(waves).sum(-1)
    weight = np.exp(-0.5 * width**2 * squared)
    near = weight > 1e-4
    shell = np.exp(-0.5 * MAGNETIZATION_WIDTH**2 * squared[near])
    phase = (weight[near] * shell)[:, None] * np.exp(-1j * waves[near] @ positions.T)
    target = weight[near] * values[near]
    matrix = (phase.conj().T @ phase).real
    matrix += 1e-4 * np.diag(matrix).max() * np.eye(len(matrix))
    return np.linalg.solve(matrix, (phase.conj().T @ target).real)


# eV: the spacing of the energies of a density of states label, DOS_STEP of scripts/collect_vasp_data.py.
DOS_STEP = 0.05
# Bohr magnetons: a run whose atoms have no larger moment is nonmagnetic.
NONMAGNETIC = 0.01

VOLT_KEYS = (
    "vacuum_potential",
    "vacuum_potential_weight",
    "band_gap",
    "band_gap_weight",
    "dos",
    "dos_shape",
    "dos_energy",
    "dos_weight",
    "fourier_density",
    "fourier_density_shape",
    "fourier_density_weight",
    "fourier_potential",
    "fourier_potential_shape",
    "fourier_potential_weight",
    "fourier_magnetization_density",
    "fourier_magnetization_density_shape",
    "fourier_magnetization_density_weight",
    "dipole_correction_fraction",
    "counter_charge",
    "counter_charge_width",
    "counter_charge_fraction",
    "excited_electrons",
    "quasi_fermi_level_splitting",
    "quasi_fermi_level_splitting_weight",
    "electronic_temperature",
    "excited_state",
    "total_magnetic_moment",
    "initial_magmoms",
    "magnetic_forces",
    "magnetic_forces_weight",
    "hubbard_u",
)


class ExtAtomicData(AtomicData):
    density_coefficients: torch.Tensor
    density_coefficients_weight: torch.Tensor
    rcell: torch.Tensor
    volume: torch.Tensor
    pbc: torch.Tensor
    total_charge: torch.Tensor
    external_field: torch.Tensor
    fermi_level: torch.Tensor
    fermi_level_weight: torch.Tensor
    enegs: torch.Tensor
    hardness: torch.Tensor
    vacuum_potential: torch.Tensor
    vacuum_potential_weight: torch.Tensor
    band_gap: torch.Tensor  # the band gap of DFT (eV), zero in a metal
    band_gap_weight: torch.Tensor
    dos: torch.Tensor
    dos_shape: torch.Tensor
    dos_energy: torch.Tensor
    dos_weight: torch.Tensor
    fourier_density: torch.Tensor
    fourier_density_shape: torch.Tensor
    fourier_density_weight: torch.Tensor
    fourier_potential: torch.Tensor
    fourier_potential_shape: torch.Tensor
    fourier_potential_weight: torch.Tensor
    fourier_magnetization_density: torch.Tensor
    fourier_magnetization_density_shape: torch.Tensor
    fourier_magnetization_density_weight: torch.Tensor
    dipole_correction_fraction: torch.Tensor
    counter_charge: torch.Tensor
    counter_charge_width: torch.Tensor
    counter_charge_fraction: torch.Tensor
    excited_electrons: torch.Tensor  # electrons promoted to the states the ground state leaves empty
    # dE/dX of DFT (eV) of an excited frame: the quasi-Fermi level of its conduction bands above that of its valence bands
    quasi_fermi_level_splitting: torch.Tensor
    quasi_fermi_level_splitting_weight: torch.Tensor
    electronic_temperature: torch.Tensor  # K, of the Fermi-Dirac filling of the states: a setting, not a label
    excited_state: torch.Tensor  # the n of the n-th excited state, of a frame with excited_electrons
    total_magnetic_moment: torch.Tensor  # Bohr magnetons, held fixed: a setting, not a label; NaN: free
    initial_magmoms: torch.Tensor  # moments (Bohr magnetons) of the atoms that the state of the frame starts from
    magnetic_forces: torch.Tensor  # -dE/dm (eV per Bohr magneton) of DFT, zero where the data give none
    magnetic_forces_weight: torch.Tensor
    hubbard_u: torch.Tensor  # U - J (eV) of every atom, 0 without +U, NaN: by its neighbours; a setting, not a label

    def __init__(
        self,
        **kwargs,
    ):
        # new bits
        density_coefficients = kwargs.pop("density_coefficients", None)
        density_coefficients_weight = kwargs.pop(
            "density_coefficients_weight", None
        )  # [,]
        electrostatic_potentials = kwargs.pop("electrostatic_potentials", None)
        electrostatic_potentials_weight = kwargs.pop(
            "electrostatic_potentials_weight", None
        )  # [,]
        rcell = kwargs.pop("rcell", None)  # [3,3]
        volume = kwargs.pop("volume", None)  # [1]
        pbc = kwargs.pop("pbc", None)  # [3,1]
        total_charge = kwargs.pop("total_charge", None)  # [1]
        external_field = kwargs.pop("external_field", None)  # [3]
        fermi_level = kwargs.pop("fermi_level", None)  # [1]
        fermi_level_weight = kwargs.pop("fermi_level_weight", None)  # [,]
        # polarizability = kwargs.pop("polarizability", None) # [3,3]
        # polarizability_weight = kwargs.pop("polarizability_weight", None) #[1]
        cluster_batch = kwargs.pop("cluster_batch", None)
        cluster_loss_weight = kwargs.pop("cluster_loss_weight", None)
        enegs = kwargs.pop("enegs", None)
        hardness = kwargs.pop("hardness", None)
        volt = {key: kwargs.pop(key, None) for key in VOLT_KEYS}
        super().__init__(**kwargs)
        assert (
            density_coefficients_weight is None
            or len(density_coefficients_weight.shape) == 0
        )
        assert (
            electrostatic_potentials_weight is None
            or len(electrostatic_potentials_weight.shape) == 0
        )
        assert (
            electrostatic_potentials is None or electrostatic_potentials.shape[-1] == 1
        )
        assert total_charge is None or len(total_charge.shape) == 0
        assert external_field is None or external_field.shape == torch.Size([1, 3])
        assert fermi_level is None or len(fermi_level.shape) == 0
        assert fermi_level_weight is None or len(fermi_level_weight.shape) == 0
        # assert polarizability is None or polarizability.shape == torch.Size([1,3,3])
        # assert polarizability_weight is None or len(polarizability_weight.shape) == 0
        assert cluster_loss_weight is None or len(cluster_loss_weight.shape) == 0

        # Aggregate data
        data = {
            "density_coefficients": density_coefficients,
            "density_coefficients_weight": density_coefficients_weight,
            "electrostatic_potentials": electrostatic_potentials,
            "electrostatic_potentials_weight": electrostatic_potentials_weight,
            "volume": volume,
            "rcell": rcell,
            "pbc": pbc,
            "total_charge": total_charge,
            "external_field": external_field,
            "fermi_level": fermi_level,
            "fermi_level_weight": fermi_level_weight,
            # "polarizability": polarizability,
            # "polarizability_weight": polarizability_weight,
            "cluster_batch": cluster_batch,
            "cluster_loss_weight": cluster_loss_weight,
            "enegs": enegs,
            "hardness": hardness,
            **volt,
        }
        for key, value in data.items():
            setattr(self, key, value)

    @classmethod
    def from_config(
        cls,
        config: Configuration,
        z_table: AtomicNumberTable,
        cutoff: float,
        heads: Optional[list] = None,
        atomic_multipoles_max_l: int = 0,
    ) -> "ExtAtomicData":
        atomic_data = super().from_config(config, z_table, cutoff, heads=heads)
        num_atoms = len(config.atomic_numbers)

        # redo cell
        edge_index, shifts, unit_shifts, cell = get_neighborhood(
            positions=config.positions, cutoff=cutoff, pbc=config.pbc, cell=config.cell
        )
        cell = (
            torch.tensor(cell, dtype=torch.get_default_dtype())
            if cell is not None
            else torch.tensor(
                3 * [0.0, 0.0, 0.0], dtype=torch.get_default_dtype()
            ).view(3, 3)
        )
        atomic_data.cell = cell

        density_coefficients = (
            torch.tensor(
                np.atleast_2d(config.properties.get("atomic_multipoles").T).T[
                    ..., : (atomic_multipoles_max_l + 1) ** 2
                ],
                dtype=torch.get_default_dtype(),
            )
            if config.properties.get("atomic_multipoles") is not None
            else torch.zeros((num_atoms, (atomic_multipoles_max_l + 1) ** 2))
        )
        # A label that a frame does not have weighs nothing, in the loss and in the errors.
        density_coefficients_weight = (
            torch.tensor(
                config.property_weights.get("atomic_multipoles"),
                dtype=torch.get_default_dtype(),
            )
            if config.property_weights.get("atomic_multipoles") is not None
            else torch.tensor(1.0, dtype=torch.get_default_dtype())
        ) * float(config.properties.get("atomic_multipoles") is not None)
        electrostatic_potentials = (
            torch.tensor(config.properties.get("electrostatic_potentials")).unsqueeze(
                -1
            )
            if config.properties.get("electrostatic_potentials") is not None
            else torch.zeros((num_atoms, 1))
        )
        electrostatic_potentials_weight = (
            torch.tensor(
                config.property_weights.get("electrostatic_potentials"),
                dtype=torch.get_default_dtype(),
            )
            if config.property_weights.get("electrostatic_potentials") is not None
            else torch.tensor(1.0, dtype=torch.get_default_dtype())
        ) * float(config.properties.get("electrostatic_potentials") is not None)
        volume = (
            torch.linalg.det(atomic_data.cell) if atomic_data.cell is not None else None
        )
        rcell = (
            2 * pi * torch.linalg.inv(atomic_data.cell.mT)
            if volume > 0
            else torch.tensor(
                3 * [0.0, 0.0, 0.0], dtype=torch.get_default_dtype()
            ).view(3, 3)
        )
        pbc = (
            torch.as_tensor(np.asarray(config.pbc, dtype=bool), dtype=torch.bool)
            if config.pbc is not None
            else torch.tensor([False, False, False], dtype=torch.bool)
        )
        total_charge = (
            torch.tensor(
                config.properties.get("total_charge"), dtype=torch.get_default_dtype()
            )
            if config.properties.get("total_charge") is not None
            else torch.tensor(0.0, dtype=torch.get_default_dtype())
        )
        external_field = (
            torch.tensor(
                config.properties.get("external_field"), dtype=torch.get_default_dtype()
            )
            if config.properties.get("external_field") is not None
            else torch.tensor([3 * [0.0]], dtype=torch.get_default_dtype())
        )
        external_field = torch.atleast_2d(external_field)
        fermi_level = (
            torch.tensor(
                config.properties.get("fermi_level"), dtype=torch.get_default_dtype()
            )
            if config.properties.get("fermi_level") is not None
            else torch.tensor(0.0, dtype=torch.get_default_dtype())
        )
        fermi_level_weight = (
            torch.tensor(
                config.property_weights.get("fermi_level"),
                dtype=torch.get_default_dtype(),
            )
            if config.property_weights.get("fermi_level") is not None
            else torch.tensor(1.0, dtype=torch.get_default_dtype())
        ) * float(config.properties.get("fermi_level") is not None)
        """ polarizability = (
            voigt_to_matrix(
                torch.tensor(config.properties.get("polarizability"), dtype=torch.get_default_dtype())
            ).unsqueeze(0)
            if config.properties.get("polarizability") is not None
            else torch.zeros((1,3,3), dtype=torch.get_default_dtype())
        ) """
        polarizability_weight = (
            torch.tensor(
                config.property_weights.get("polarizability"),
                dtype=torch.get_default_dtype(),
            )
            if config.property_weights.get("polarizability") is not None
            else torch.tensor(0.0, dtype=torch.get_default_dtype())
        )
        cluster_batch = (
            torch.tensor(config.properties.get("molID"), dtype=torch.long)
            if config.properties.get("molID") is not None
            else torch.zeros((num_atoms,), dtype=torch.long)
        )
        cluster_loss_weight = (
            torch.tensor(
                config.property_weights.get("molID"), dtype=torch.get_default_dtype()
            )
            if config.property_weights.get("molID") is not None
            else torch.tensor(0.0, dtype=torch.get_default_dtype())
        )
        enegs = (
            torch.tensor(
                config.properties.get("enegs"), dtype=torch.get_default_dtype()
            )
            if config.properties.get("enegs") is not None
            else torch.zeros((num_atoms))
        )
        hardness = (
            torch.tensor(
                config.properties.get("hardness"), dtype=torch.get_default_dtype()
            )
            if config.properties.get("hardness") is not None
            else torch.zeros((num_atoms))
        )
        def label(name, default):
            value = config.properties.get(name)
            return torch.tensor(default if value is None else value, dtype=torch.get_default_dtype())

        def weight(name):
            return torch.tensor(config.property_weights.get(name, 0.0), dtype=torch.get_default_dtype())

        def fourier(name):
            # [2, nx, ny, nz] real and imaginary parts of the unnormalized FFT, stored flat
            value = config.properties.get(name)
            if value is None:
                return torch.zeros((0,), dtype=torch.cdouble), torch.zeros((3,), dtype=torch.long)
            value = torch.as_tensor(np.asarray(value), dtype=torch.get_default_dtype())
            value = torch.complex(value[0], value[1])
            return value.reshape(-1), torch.tensor(value.shape, dtype=torch.long)

        def projected(name):
            # [1, energies] density of states of the cell (states/eV) at DOS_STEP * j, j = -n..n, from the Fermi
            # level, or one row per atom; stored flat with its shape
            value = config.properties.get(name)
            if value is None:
                return (torch.zeros((0,), dtype=torch.float32), torch.zeros((2,), dtype=torch.long),
                        torch.zeros((0,), dtype=torch.float32))
            value = np.asarray(value, dtype=float)
            value = value.reshape(1, -1) if value.ndim == 1 else value
            if value.ndim != 2 or value.shape[0] not in (1, num_atoms):
                raise ValueError(f"A {name} label needs one row for the cell or one per atom, not shape {value.shape}")
            value = value.sum(0, keepdims=True)
            if value.shape[1] % 2 == 0 or value.shape[1] < 3:
                raise ValueError(f"A {name} label needs an odd number of energies around the Fermi level, not {value.shape[1]}")
            n = value.shape[1] // 2
            return (torch.as_tensor(value, dtype=torch.float32).reshape(-1), torch.tensor(value.shape, dtype=torch.long),
                    torch.as_tensor(DOS_STEP * np.arange(-n, n + 1), dtype=torch.float32))

        def atomic(name, *shape):
            # one row of this shape per atom, zeros without the array
            value = config.properties.get(name)
            value = np.zeros((num_atoms, *shape)) if value is None else np.asarray(value, dtype=float)
            if value.shape != (num_atoms, *shape):
                raise ValueError(f"{name} has the shape {value.shape}, not {(num_atoms, *shape)}")
            return torch.tensor(value, dtype=torch.get_default_dtype())

        dos, dos_shape, dos_energy = projected("dos")
        fourier_density, fourier_density_shape = fourier("fourier_density")
        fourier_potential, fourier_potential_shape = fourier("fourier_potential")
        # the magnetization density of spin-polarized DFT, spin-up minus spin-down electrons
        fourier_magnetization_density, fourier_magnetization_density_shape = fourier("fourier_magnetization_density")
        # the magnetic state of a training frame is that of its magnetization density, whichever DFT has found
        density = config.properties.get("fourier_magnetization_density")
        if density is not None:
            moments = atomic_moments(np.asarray(density, dtype=float), np.asarray(config.cell, dtype=float),
                                     np.asarray(config.positions))
            # where no atom has a moment it is the nonmagnetic state, exactly
            config.properties["initial_magmoms"] = moments * (np.abs(moments).max() > NONMAGNETIC)
        # collinear moments are numbers, others vectors
        components = (3,) if np.ndim(config.properties.get("initial_magmoms")) == 2 else ()
        volt = dict(
            # field-free: the vacuum potential of the charges, without the applied sawtooth
            vacuum_potential=label("vacuum_potential", 0.0) - applied_sawtooth(config.cell, config.pbc, external_field),
            vacuum_potential_weight=weight("vacuum_potential"),
            band_gap=label("band_gap", 0.0),
            band_gap_weight=weight("band_gap"),
            dos=dos,
            dos_shape=dos_shape,
            dos_energy=dos_energy,
            dos_weight=weight("dos"),
            fourier_density=fourier_density,
            fourier_density_shape=fourier_density_shape,
            fourier_density_weight=weight("fourier_density"),
            fourier_potential=fourier_potential,
            fourier_potential_shape=fourier_potential_shape,
            fourier_potential_weight=weight("fourier_potential"),
            fourier_magnetization_density=fourier_magnetization_density,
            fourier_magnetization_density_shape=fourier_magnetization_density_shape,
            fourier_magnetization_density_weight=weight("fourier_magnetization_density"),
            dipole_correction_fraction=label("dipole_correction_fraction", 0.5),
            counter_charge=label("counter_charge", 0.0),
            counter_charge_width=label("counter_charge_width", 0.0),
            counter_charge_fraction=label("counter_charge_fraction", 0.0),
            excited_electrons=label("excited_electrons", 0.0),
            quasi_fermi_level_splitting=label("quasi_fermi_level_splitting", 0.0),
            quasi_fermi_level_splitting_weight=weight("quasi_fermi_level_splitting"),
            electronic_temperature=label("electronic_temperature", 0.0),
            excited_state=label("excited_state", 1.0),
            total_magnetic_moment=label("total_magnetic_moment", float("nan")),
            initial_magmoms=atomic("initial_magmoms", *components),
            magnetic_forces=atomic("magnetic_forces", *components),
            magnetic_forces_weight=weight("magnetic_forces"),
            hubbard_u=atomic("hubbard_u"),
        )
        # an excited state of a total moment M is one of M/2 excited electrons, T1 and T2 of one
        moment = torch.nan_to_num(volt["total_magnetic_moment"]).abs()
        if config.properties.get("excited_state") is not None and float(volt["excited_electrons"]) == 0.0:
            volt["excited_electrons"] = 0.5 * moment.to(volt["excited_electrons"])
        if float(volt["excited_state"]) > 1.0 and float(volt["excited_electrons"]) == 0.0:
            raise ValueError("excited_state = 2, 3, ... is a state of excited_electrons = 1: S2, S3, ..., or T2, T3, "
                             "... with total_magnetic_moment = 2")
        return cls(
            **volt,
            edge_index=atomic_data.edge_index,
            positions=atomic_data.positions,
            shifts=atomic_data.shifts,
            unit_shifts=atomic_data.unit_shifts,
            cell=cell,  # use cell from new neighbourhood fn
            node_attrs=atomic_data.node_attrs,
            weight=atomic_data.weight,
            head=atomic_data.head,
            energy_weight=atomic_data.energy_weight,
            forces_weight=atomic_data.forces_weight,
            stress_weight=atomic_data.stress_weight,
            virials_weight=atomic_data.virials_weight,
            dipole_weight=atomic_data.dipole_weight * float(config.properties.get("dipole") is not None),
            charges_weight=atomic_data.charges_weight,
            forces=atomic_data.forces,
            energy=atomic_data.energy,
            stress=atomic_data.stress,
            virials=atomic_data.virials,
            dipole=atomic_data.dipole,
            charges=atomic_data.charges,
            polarizability=atomic_data.polarizability,
            polarizability_weight=polarizability_weight,
            elec_temp=atomic_data.elec_temp,  # new things below
            density_coefficients=density_coefficients,
            density_coefficients_weight=density_coefficients_weight,
            electrostatic_potentials=electrostatic_potentials,
            electrostatic_potentials_weight=electrostatic_potentials_weight,
            volume=volume,
            rcell=rcell,
            pbc=pbc,
            total_charge=total_charge,
            external_field=external_field,
            fermi_level=fermi_level,
            fermi_level_weight=fermi_level_weight,
            cluster_batch=cluster_batch,
            cluster_loss_weight=cluster_loss_weight,
            enegs=enegs,
            hardness=hardness,
        )
