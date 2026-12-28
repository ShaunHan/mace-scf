import math

import torch

from mace.tools import TensorDict
from mace.tools.torch_geometric import Batch
from mace.tools.scatter import scatter_sum, scatter_mean
from copy import deepcopy

from mace.modules.loss import (
    weighted_mean_squared_error_energy,
    mean_squared_error_forces,
    weighted_mean_squared_stress,
)
from .utils import compute_effective_index
from .atomic_response import gaussian_step
import logging


def weighted_mean_squared_error_charge(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # charge: [n_graphs, ]
    configs_weight = ref.weight # [n_graphs, ]
    num_graphs = ref.ptr.numel() - 1
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]) # [n_graphs, ]
    total_charge = scatter_sum(
        src=pred["density_coefficients"][:,0], index=ref["batch"], dim=-1, dim_size=num_graphs
    ) # [n_graphs, ]
    return torch.mean(configs_weight * torch.square( (ref["total_charge"] - total_charge) / num_atoms)) 


def weighted_mean_squared_error_charge_extensive(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # charge: [n_graphs, ]
    configs_weight = ref.weight # [n_graphs, ]
    num_graphs = ref.ptr.numel() - 1
    total_charge = scatter_sum(
        src=pred["density_coefficients"][:,0], index=ref["batch"], dim=-1, dim_size=num_graphs
    ) # [n_graphs, ]
    return torch.mean(configs_weight * torch.square(ref["total_charge"] - total_charge))  


def weighted_mean_squared_error_fermi(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # fermi level: [n_graphs, ]
    configs_weight = ref.weight * ref.fermi_level_weight  # [n_graphs, ]
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]) # [n_graphs, ]
    assert ref["fermi_level"].shape == pred['fermi_level'].shape
    return torch.mean(configs_weight * torch.square( (ref["fermi_level"] - pred['fermi_level']) / num_atoms))


def weighted_mean_squared_error_fermi_extensive(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # fermi level: [n_graphs, ]
    configs_weight = ref.weight * ref.fermi_level_weight  # [n_graphs, ]
    assert ref["fermi_level"].shape == pred['fermi_level'].shape
    return torch.mean(configs_weight * torch.square( (ref["fermi_level"] - pred['fermi_level']) ))


def weighted_mean_squared_error_dma(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # dma: [n_atoms, many]
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(
        -1
    )  # [n_atoms, 1]
    configs_density_coefficients_weight = torch.repeat_interleave(
        ref.density_coefficients_weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    assert ref["density_coefficients"].shape == pred["density_coefficients"].shape
    sq_error = torch.square(
        ref["density_coefficients"] - pred["density_coefficients"]
    )  # [n_nodes, (max_l+1)**2]

    return torch.mean(configs_weight * configs_density_coefficients_weight * sq_error)


def weighted_mean_squared_error_dipole(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # dipole: [n_graphs, 3]
    configs_weight = ref.weight.view(-1, 1)  # [n_graphs, 1]
    configs_dipole_weight = ref.dipole_weight.view(-1, 3)  # [n_graphs, 3]
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).view(-1, 1)  # [n_graphs, 1]
    return torch.mean(
        configs_weight
        * configs_dipole_weight
        * torch.square((ref["dipole"] - pred["dipole"]) / num_atoms)
    )


def weighted_mean_squared_error_dipole_extensive(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # dipole: [n_graphs, 3]
    configs_weight = ref.weight.view(-1, 1)  # [n_graphs, 1]
    configs_dipole_weight = ref.dipole_weight.view(-1, 3)  # [n_graphs, 3]
    return torch.mean(
        configs_weight
        * configs_dipole_weight
        * torch.square(ref["dipole"] - pred["dipole"])
    )


def weighted_mean_squared_error_esp(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # esp: [n_atoms, 1]
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(
        -1
    )  # [n_atoms, 1]
    configs_electrostatic_potentials_weight = torch.repeat_interleave(
        ref.electrostatic_potentials_weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    sq_error = torch.square(
        pred["esps_dft"].view(-1, 1) - pred["esps"].view(-1, 1)
    )  # [n_nodes, 1]

    return torch.mean(configs_weight * configs_electrostatic_potentials_weight * sq_error)


def weighted_mean_squared_error_field_feats(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # esp: [n_atoms, 1]
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(
        -1
    )  # [n_atoms, 1]
    configs_electrostatic_potentials_weight = torch.repeat_interleave(
        ref.electrostatic_potentials_weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    sq_error = torch.mean(torch.square(
        pred["feats_no_mu_model"] - pred["feats_no_mu_dft"]
    ), axis=-1).view(-1,1)  # [n_nodes, 1]

    return torch.mean(configs_weight * configs_electrostatic_potentials_weight * sq_error)


def weighted_mean_squared_error_polarizability(
    ref: Batch, pred: TensorDict
) -> torch.Tensor:
    configs_weight = ref.weight.view(-1, 1, 1) 
    configs_polarizability_weight = ref.polarizability_weight.view(-1, 1, 1)  
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).view(-1, 1, 1)  
    sq_error = torch.square(
        (ref["polarizability"].view(-1, 3, 3) - pred["polarizability"]) / num_atoms
    )
    return torch.mean(configs_weight * configs_polarizability_weight * sq_error)


def weighted_mean_squared_cluster_virial_extensive(
    ref: Batch, pred: TensorDict
) -> torch.Tensor:
    num_graphs = ref.ptr.numel() - 1
    mol_ids, unique_combinations = compute_effective_index([ref["batch"], ref["cluster_batch"]])
    
    pred_molecule_forces = scatter_sum(pred["forces"], mol_ids, dim=0)
    ref_molecule_forces = scatter_sum(ref["forces"], mol_ids, dim=0)
    molecule_centers = scatter_mean(ref["positions"], mol_ids, dim=0)

    cluster_delta_work = torch.sum(
        molecule_centers * (pred_molecule_forces - ref_molecule_forces), dim=1, keepdim=True
    ) # [n_mols, 1]

    config_delta_work = scatter_sum(
        cluster_delta_work, unique_combinations[:,0], dim=0, dim_size=num_graphs
    ) # [n_graphs, 1]

    configs_weight = ref.weight.view(-1, 1)  # [n_graphs, 1]
    configs_cluster_virial_weight = ref.cluster_loss_weight.view(-1, 1)  # [n_graphs, 1]

    return torch.mean(configs_weight * configs_cluster_virial_weight * torch.square(config_delta_work))


def weighted_mean_squared_cluster_virial(
    ref: Batch, pred: TensorDict
) -> torch.Tensor:
    num_graphs = ref.ptr.numel() - 1
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).view(-1, 1) # [n_graphs, 1]
    mol_ids, unique_combinations = compute_effective_index([ref["batch"], ref["cluster_batch"]])
    
    pred_molecule_forces = scatter_sum(pred["forces"], mol_ids, dim=0)
    ref_molecule_forces = scatter_sum(ref["forces"], mol_ids, dim=0)
    molecule_centers = scatter_mean(ref["positions"], mol_ids, dim=0)

    cluster_delta_work = torch.sum(
        molecule_centers * (pred_molecule_forces - ref_molecule_forces), dim=1, keepdim=True
    ) # [n_mols, 1]

    config_delta_work = scatter_sum(
        cluster_delta_work, unique_combinations[:,0], dim=0, dim_size=num_graphs
    ) # [n_graphs, 1]

    configs_weight = ref.weight.view(-1, 1)  # [n_graphs, 1]
    configs_cluster_virial_weight = ref.cluster_loss_weight.view(-1, 1)  # [n_graphs, 1]

    return torch.mean(configs_weight * configs_cluster_virial_weight * torch.square(config_delta_work) / num_atoms)


def weighted_mean_squared_molecular_forces(
    ref: Batch, pred: TensorDict
) -> torch.Tensor:
    num_graphs = ref.ptr.numel() - 1
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).view(-1, 1) # [n_graphs, 1]
    mol_ids, unique_combinations = compute_effective_index([ref["batch"], ref["cluster_batch"]])
    
    pred_molecule_forces = scatter_sum(pred["forces"], mol_ids, dim=0) # [n_mols, 3]
    ref_molecule_forces = scatter_sum(ref["forces"], mol_ids, dim=0) # [n_mols, 3]
    err = scatter_sum(
        (pred_molecule_forces - ref_molecule_forces)**2, unique_combinations[:,0], dim=0, dim_size=num_graphs
    ) # [n_graphs, 1]

    configs_weight = ref.weight.view(-1, 1)  # [n_graphs, 1]
    configs_forces_weight = ref.forces_weight.view(-1, 1)  # [n_graphs, 1]

    return torch.mean(configs_weight * configs_forces_weight * err / num_atoms)


def fermi_level_gradient_function(
    ref: Batch, pred: TensorDict
) -> torch.Tensor:
    return torch.mean(torch.relu(pred["dq_dmu"]))


def final_terms_fixedpoint_scf_stability(
    ref: Batch, pred: TensorDict
) -> torch.Tensor:
    num_graphs = ref.ptr.numel() - 1
    difference = pred["charges_history"][...,-1] - pred["charges_history"][...,-2]
    return torch.mean(
        torch.abs(difference)
    )


class FixedPointStability(torch.nn.Module):
    def __init__(self, smooth=True, beta=10.0, offset=1.0):
        super().__init__()
        if smooth:
            self.activation = torch.nn.Softplus(beta=beta, threshold=20.0)
        else:
            self.activation = torch.nn.relu
        self.offset = offset    
    
    def __call__(self, ref: Batch, pred: TensorDict) -> torch.Tensor:
        num_graphs = ref.ptr.numel() - 1
        # scf_random_vector_stability_loss: [n_graphs, 1]
        perturbation_norms = scatter_sum(
            pred["perturbing_vector"] ** 2, ref["batch"], dim=0, dim_size=num_graphs
        )
        output_norms = scatter_sum(
            pred["perturbed_density"] ** 2, ref["batch"], dim=0, dim_size=num_graphs
        )
        return torch.mean(self.activation(output_norms / perturbation_norms - self.offset))


def weighted_mean_squared_error_vacuum_potential(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # vacuum_potential: [n_graphs, ]
    configs_weight = ref.weight * ref.vacuum_potential_weight  # [n_graphs, ]
    return torch.mean(configs_weight * torch.square(ref["vacuum_potential"] - pred["vacuum_potential"]))


def weighted_mean_squared_error_band_gap(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # band_gap_parts: [n_graphs, 2], the parts of the band gap below and above the Fermi level: the Fermi level
    # of an insulator lies in the middle of its gap, so that each part is half the label
    if pred.get("band_gap_parts") is None:
        return ref.weight.new_zeros(())
    configs_weight = ref.weight * ref.band_gap_weight  # [n_graphs, ]
    error = pred["band_gap_parts"] - 0.5 * ref["band_gap"].reshape(-1, 1)
    return torch.mean(configs_weight * error.square().sum(-1))


def weighted_mean_squared_error_quasi_fermi_level_splitting(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # quasi_fermi_level_splitting: [n_graphs, ], of the excited frames. The splitting is dE/dX, the derivative of the
    # energy with respect to the excited electrons X, as a force is its derivative with respect to a position: the
    # energy of an excited state is that of its ground state and the integral of the splitting from 0 to X. The label
    # holds the slope of the energy along X where the energy label holds its value. Its error counts as the energy
    # error per atom that it makes over the excitation: an error that grows from 0 at X = 0, where the band gap label
    # holds the splitting, to delta at X is an energy error X delta / 2. The term has the unit of energy_per_atom and
    # takes its weight.
    if pred.get("quasi_fermi_level_splitting") is None:
        return ref.weight.new_zeros(())
    num_atoms = ref.ptr[1:] - ref.ptr[:-1]  # [n_graphs, ]
    excited_electrons = ref.excited_electrons.reshape(-1)
    configs_weight = ref.weight * ref.quasi_fermi_level_splitting_weight * (excited_electrons != 0.0)  # [n_graphs, ]
    error = ref["quasi_fermi_level_splitting"].reshape(-1) - pred["quasi_fermi_level_splitting"].reshape(-1)
    return torch.mean(configs_weight * torch.square(0.5 * excited_electrons * error / num_atoms))


def mean_squared_error_magnetic_forces(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # magnetic_forces: [n_atoms, ] or [n_atoms, 3], -dE/dm at the constrained moments of DFT
    if pred.get("magnetic_forces") is None:
        return ref.weight.new_zeros(())
    configs_weight = (ref.weight * ref.magnetic_forces_weight)[ref.batch]  # [n_atoms, ]
    error = (ref["magnetic_forces"] - pred["magnetic_forces"]).reshape(len(configs_weight), -1)
    return torch.mean(configs_weight[:, None] * torch.square(error))


def label_electrons(ref: Batch, energies: torch.Tensor, width: float):
    """States of every density of states label between its Fermi level and each of energies, electrons above and
    holes below it, smoothed by Gaussian steps of width; and the energies at least two widths inside the label."""
    shapes = ref["dos_shape"].reshape(-1, 2).tolist()
    energies = energies.double()
    counts = torch.zeros((len(shapes), len(energies)), dtype=torch.float64, device=energies.device)
    held = torch.zeros((len(shapes), len(energies)), dtype=torch.bool, device=energies.device)
    start = first = 0
    for graph, (rows, bins) in enumerate(shapes):
        if rows == 0:
            continue
        states = ref["dos"][start:start + rows * bins].reshape(rows, bins).to(counts).sum(0)
        energy = ref["dos_energy"][first:first + bins].to(counts)
        start, first = start + rows * bins, first + bins
        low, high = float(energy[0]) + 2.0 * width, float(energy[-1]) - 2.0 * width
        if not low < 0.0 < high:
            continue
        number = states * (energy[1] - energy[0])
        counts[graph] = (number * (gaussian_step((energies[:, None] - energy) / width)
                                   - gaussian_step(-energy / width))).sum(-1)
        held[graph] = (energies >= low) & (energies <= high)
    return counts, held


def dos_squared_errors(ref: Batch, pred: TensorDict):
    """Mean squared error of the states per atom of every graph over the energies its label holds, and whether it
    has a label."""
    # dos_electrons: [n_graphs, n_energies], states per atom between the Fermi level and each of dos_energies
    electrons, held = label_electrons(ref, pred["dos_energies"], float(pred["dos_width"]))
    held = held & pred["dos_electrons_mask"][:, None]
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1])[:, None]
    error = torch.where(held, pred["dos_electrons"] - electrons.to(pred["dos_electrons"]) / num_atoms, 0.0)
    number = held.sum(-1)
    return error.square().sum(-1) / number.clamp_min(1), number > 0


def weighted_mean_squared_error_dos(ref: Batch, pred: TensorDict) -> torch.Tensor:
    if pred.get("dos_electrons") is None:
        return ref.weight.new_zeros(())
    configs_weight = ref.weight * ref.dos_weight  # [n_graphs, ]
    return torch.mean(configs_weight * dos_squared_errors(ref, pred)[0])


def collate_fft(values, shapes, grid):
    """Flattened FFT labels of every graph on the common grid of the batch, [n_graphs, n_modes, 2]."""
    output, offset = [], 0
    for shape in shapes.reshape(-1, 3).tolist():
        size = math.prod(shape)
        target = values.new_zeros(grid)
        if size:  # a graph without this label, a molecule among crystals, holds no mode
            modes = [torch.fft.fftfreq(n, d=1.0 / n, device=values.device).round().long() for n in shape]
            value = values[offset:offset + size].reshape(shape)
            offset += size
            index = [m % g for m, g in zip(modes, grid)]
            keep = [(m.abs() <= (g - 1) // 2) for m, g in zip(modes, grid)]
            target[torch.meshgrid(*[i[k] for i, k in zip(index, keep)], indexing="ij")] = value[torch.meshgrid(
                *[torch.nonzero(k)[:, 0] for k in keep], indexing="ij")] * (math.prod(grid) / size)
        output.append(target.reshape(-1))
    output = torch.stack(output)
    return torch.stack((output.real, output.imag), -1)


def fourier_label(ref: Batch, pred: TensorDict, key: str):
    """FFT label of every graph on the k-vectors of the prediction, and the modes the label holds."""
    grid = pred["k_vectors_grid_shape"].tolist()
    label = collate_fft(ref[key], ref[key + "_shape"], grid).to(pred[key])
    modes = torch.cartesian_prod(*[torch.fft.fftfreq(n, d=1.0 / n, device=label.device).round() for n in grid])
    half = torch.div(ref[key + "_shape"].reshape(-1, 3) - 1, 2, rounding_mode="floor").to(label.device)
    return label, (modes[None].abs() <= half[:, None]).all(-1)


def spectral_errors(ref: Batch, pred: TensorDict, key: str, widths):
    """Parseval mean squares of a Fourier prediction minus its label, both smeared by Gaussians of widths (A), per
    graph. Potentials are compared without their mean."""
    configs_weight = ref.weight * getattr(ref, key + "_weight")  # [n_graphs, ]
    if pred.get(key) is None or ref[key].numel() == 0:
        return [configs_weight * 0.0 for _ in widths]
    label, held = fourier_label(ref, pred, key)
    k2 = pred["k_vectors"].square().sum(-1)
    active = pred["k_vectors_mask"] & held & (configs_weight > 0)[:, None]
    if key == "fourier_potential":
        active = active & (k2 > 0)
    errors = []
    for width in widths:
        smeared = (pred[key] - label) * torch.exp(-0.5 * width**2 * k2)[..., None]
        difference = torch.where(active[..., None], smeared, 0.0)
        errors.append(configs_weight * difference.square().sum((-1, -2))
                      / pred["k_vectors_grid_shape"].prod().to(difference).square())
    return errors


class FourierError:
    # [n_graphs, n_modes, 2], the FFT of a field on the grid of k_vectors, summed over smearing widths (A)
    key, scale, smearing_widths = "", 1.0, []

    def __init__(self, smearing_widths=None):
        if smearing_widths is not None:
            self.smearing_widths = [float(width) for width in smearing_widths]

    def __call__(self, ref: Batch, pred: TensorDict) -> torch.Tensor:
        return torch.mean(sum(spectral_errors(ref, pred, self.key, self.smearing_widths))) / self.scale


class FourierDensityError(FourierError):
    # (me/A^3)^2
    key, scale, smearing_widths = "fourier_density", 1e-6, [3.0]


class FourierPotentialError(FourierError):
    # V^2
    key, scale, smearing_widths = "fourier_potential", 1.0, [0.0, 1.5]


class FourierMagnetizationDensityError(FourierError):
    # (hundredths of a Bohr magneton/A^3)^2
    key, scale, smearing_widths = "fourier_magnetization_density", 1e-4, [1.0]


def replay_loss(ref: Batch, pred: TensorDict) -> torch.Tensor:
    # replay: [], loss of the replay head of a multihead finetuning on its own frames
    return pred["replay"] if "replay" in pred else ref.weight.new_zeros(())


_LOSS_FUNCTIONS = {
    "energy_per_atom": weighted_mean_squared_error_energy,
    "forces": mean_squared_error_forces,
    "stress": weighted_mean_squared_stress,
    "atomic_multipoles": weighted_mean_squared_error_dma,
    "total_charge": weighted_mean_squared_error_charge_extensive,
    "dipole": weighted_mean_squared_error_dipole_extensive,
    "total_charge_per_atom": weighted_mean_squared_error_charge,
    "dipole_per_atom": weighted_mean_squared_error_dipole,
    "polarizability": weighted_mean_squared_error_polarizability,
    "fermi_level_per_atom": weighted_mean_squared_error_fermi,
    "fermi_level": weighted_mean_squared_error_fermi_extensive,
    "esps": weighted_mean_squared_error_esp,
    "cluster_virial_per_atom": weighted_mean_squared_cluster_virial,
    "cluster_virial": weighted_mean_squared_cluster_virial_extensive,
    "molecular_forces": weighted_mean_squared_molecular_forces,
    "fixedpoint_scf_stability": FixedPointStability,
    "fermi_level_gradient": fermi_level_gradient_function,
    "final_terms_fixedpoint_scf_stability": final_terms_fixedpoint_scf_stability,
    "field_features": weighted_mean_squared_error_field_feats,
    "vacuum_potential": weighted_mean_squared_error_vacuum_potential,
    "band_gap": weighted_mean_squared_error_band_gap,
    "quasi_fermi_level_splitting": weighted_mean_squared_error_quasi_fermi_level_splitting,
    "magnetic_forces": mean_squared_error_magnetic_forces,
    "dos": weighted_mean_squared_error_dos,
    "fourier_density": FourierDensityError,
    "fourier_potential": FourierPotentialError,
    "fourier_magnetization_density": FourierMagnetizationDensityError,
    "replay": replay_loss,
}

class WeightedLoss(torch.nn.Module):
    def __init__(
        self,
        _weights_and_options,
    ):
        super().__init__()
        self.loss_weights = {}
        self.loss_fns = {}
        weights_and_options = deepcopy(_weights_and_options)
        for name, options in weights_and_options.items():
            if not name in _LOSS_FUNCTIONS:
                raise ValueError(f"requested `{name}` in loss, which is not recognised")
            self.loss_weights[name] = options["weight"]
            if len(options) > 1 or isinstance(_LOSS_FUNCTIONS[name], type):
                options.pop("weight")
                self.loss_fns[name] = _LOSS_FUNCTIONS[name](**options)
            else:
                self.loss_fns[name] = _LOSS_FUNCTIONS[name]
        
    def forward(self, ref: Batch, pred: TensorDict) -> torch.Tensor:
        loss = 0.
        logstring = "loss breakdown: "
        # set weights to discount non-converged scf
        if "loss_weight_modifier" in pred:
            data_weight = torch.clone(ref.weight)
            ref.weight = ref.weight * pred["loss_weight_modifier"]
        for name, func in self.loss_fns.items():
            loss_component = self.loss_weights[name] * func(ref, pred)
            loss += loss_component
            logstring += f'{name}: {loss_component}, ' 
        logging.debug(logstring)
        if "loss_weight_modifier" in pred:
            ref.weight = data_weight
        return loss

    def __repr__(self):
        string = f"{self.__class__.__name__}("
        for name in self.loss_fns:
            string += f"{name}_weight={self.loss_weights[name]}, "
            if hasattr(self.loss_fns[name], "smearing_widths"):
                string += f"{name}_smearing_widths={self.loss_fns[name].smearing_widths}, "
        return string + ")"