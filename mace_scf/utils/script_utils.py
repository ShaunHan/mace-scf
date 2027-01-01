from mace.modules.models import (
    ScaleShiftMACE,
    MACE,
)
from collections import defaultdict
import dataclasses
import logging
from typing import Dict, List, Optional, Tuple, Union

from ase.data import chemical_symbols
import numpy as np
import torch
from prettytable import PrettyTable
from torch_ema import ExponentialMovingAverage

from mace.tools import AtomicNumberTable, torch_geometric
import mace.tools.scripts_utils
from mace.tools.scatter import scatter_sum
from mace.tools.tables_utils import custom_key  as mace_table_custom_key
from mace.tools.torch_tools import to_numpy
from mace.tools.utils import compute_mae, compute_q95, compute_rmse

# update
from mace import data
from ..data import ExtAtomicData
from ..electrostatics.loss import (
    FourierMagnetizationDensityError,
    dos_squared_errors,
    fourier_label,
    spectral_errors,
)



@dataclasses.dataclass
class SubsetCollection:
    train: data.Configurations
    valid: data.Configurations
    tests: List[Tuple[str, data.Configurations]]


NEW_TABLE_TYPES = [
    "DensityCoefficientsRMSE", 
    "DensityEnergyRMSE", 
    "PerAtomRMSE",
    "DipoleRMSE",
    "DensityDipoleRMSE",
    "EnergyDensityDipoleRMSE",
    "EnergyDipolePotentialsRMSE",
    "FullRMSE",
]

# targets of FullRMSE: name and column, unit, digits, metric of evaluate (in thousandths of the unit) and the loss terms
# that train it. Energy and forces are always shown, every other target where a loss trains it or the frames have its
# label. No loss trains the band edges (None).
FULL_RMSE = (
    ("E_per_atom", "E / meV / atom", "meV", 1, "rmse_e_per_atom", ()),
    ("F", "F / meV / A", "meV / A", 1, "rmse_f", ()),
    ("stress", "stress / meV / A^3", "meV / A^3", 1, "rmse_stress", ("stress",)),
    ("virials_per_atom", "virials / meV / atom", "meV", 1, "rmse_virials_per_atom", ("stress",)),
    ("Mu_per_atom", "dipole / me A / atom", "meA", 2, "rmse_mu_per_atom", ("dipole", "dipole_per_atom")),
    ("polarizability_per_atom", "polarizability / me A^2 / V / atom", "me A^2 / V", 2,
     "rmse_polarizability_per_atom", ("polarizability",)),
    ("DMA", "DMA / me A^l", "me A^l", 2, "rmse_dma", ("atomic_multipoles",)),
    ("Q", "Q / me", "me", 2, "rmse_total_charge", ("total_charge", "total_charge_per_atom")),
    ("rho", "rho {} A / me / A^3", "me / A^3", 2, "fourier_density", ("fourier_density",)),
    ("ESP", "ESP {} A / mV", "mV", 1, "fourier_potential", ("fourier_potential",)),
    ("mag", "mag {} A / m muB / A^3", "m muB / A^3", 2, "fourier_magnetization_density",
     ("fourier_magnetization_density",)),
    ("magmom_per_atom", "magmom / m muB / atom", "m muB", 2, "rmse_magnetic_moment",
     ("fourier_magnetization_density",)),
    ("Fmag", "Fmag / meV / muB", "meV / muB", 1, "rmse_magnetic_forces", ("magnetic_forces",)),
    ("EF", "EF / meV", "meV", 1, "rmse_fermi_level", ("fermi_level", "fermi_level_per_atom")),
    ("WF", "WF / meV", "meV", 1, "rmse_work_function", ("vacuum_potential",)),
    ("ESPvac", "ESPvac / mV", "mV", 1, "rmse_vacuum_potential", ("vacuum_potential",)),
    ("VBM_CBM", "VBM_CBM / meV", "meV", 1, "rmse_vbm_cbm", None),
    ("Eg", "Eg / meV", "meV", 1, "rmse_band_gap", ("band_gap", "dos")),
    ("QFLS", "QFLS / meV", "meV", 1, "rmse_quasi_fermi_level_splitting", ("quasi_fermi_level_splitting",)),
    ("DOS", "DOS / me / atom", "me", 1, "rmse_dos", ("dos",)),
)

# targets whose frames of the largest errors go to the debug log
LARGEST_ERRORS = {
    "energy": "the energy per atom",
    "fermi_level": "the Fermi level",
    "work_function": "the work function",
    "band_gap": "the band gap",
    "quasi_fermi_level_splitting": "the quasi-Fermi level splitting",
}


def fourier_smearing_widths(loss_fn):
    """Smearing widths (A) at which each Fourier field is validated: those of its loss, else 0 A (raw), for a
    magnetization density the default widths of its loss."""
    untrained = {"fourier_density": [0.0], "fourier_potential": [0.0],
                 "fourier_magnetization_density": FourierMagnetizationDensityError.smearing_widths}
    return {key: loss_fn.loss_fns[key].smearing_widths if key in loss_fn.loss_fns else widths
            for key, widths in untrained.items()}


def full_rmse_targets(loss_fn, *metrics):
    """Targets of FULL_RMSE that the loss trains or one of the metrics holds: (name, column, unit, digits, keys)."""
    terms, widths, shown = set(loss_fn.loss_fns), fourier_smearing_widths(loss_fn), []
    for name, column, unit, digits, metric, needs in FULL_RMSE:
        label = "/".join(f"{w:g}" for w in widths.get(metric, ()))
        keys = [f"rmse_{metric}_{w:g}A" for w in widths[metric]] if metric in widths else [metric]
        held = metric != "rmse_total_charge" and any(key in m for m in metrics for key in keys)
        if needs == () or terms & set(needs or ()) or held:
            shown.append((f"{name}({label} A)" if label else name, column.format(label), unit, digits, keys))
    return shown


def thousandths(metrics, keys, digits):
    return "/".join(f"{1e3 * metrics.get(key, float('nan')):.{digits}f}" for key in keys)


def log_full_rmse(valid_loss, metrics, epoch, loss_fn):
    """The FullRMSE line of an epoch, and the frames of its largest errors for the debug log."""
    errors = ", ".join(f"RMSE_{name}={thousandths(metrics, keys, digits)} {unit}"
                       for name, _, unit, digits, keys in full_rmse_targets(loss_fn, metrics))
    logging.info(f"Epoch {epoch}: loss={valid_loss:.4f}, {errors}")
    for key, name in LARGEST_ERRORS.items():
        if f"largest_{key}" in metrics:
            logging.debug(f"Largest validation errors of {name}, label - model (meV) and share of the squared error: "
                          f"{metrics[f'largest_{key}']}")



def create_error_table(
    table_type: str,
    all_data_loaders: dict,
    model: torch.nn.Module,
    model_eval_wrapper,
    loss_fn: torch.nn.Module,
    log_wandb: bool,
    device: str,
    distributed: bool = False,
) -> PrettyTable:
    from .train import evaluate  # which needs the errors of this module

    assert table_type in NEW_TABLE_TYPES

    if log_wandb:
        import wandb
    table = PrettyTable()

    if table_type == "DensityCoefficientsRMSE":
        table.field_names = [
            "config_type", 
            "RMSE DMA / e A^l", 
            "rel DMA %",
            "RMSE qs",
            "RMSE dipoles"
        ]
    elif table_type == "DensityEnergyRMSE":
        table.field_names = [
            "config_type",
            "RMSE E / meV / atom",
            "RMSE F / meV / A",
            "relative F RMSE %",
            "RMSE DMA / e A^l",
        ]
    elif table_type == "PerAtomRMSE":
        table.field_names = [
            "config_type",
            "RMSE E / meV / atom",
            "RMSE F / meV / A",
            "relative F RMSE %",
        ]
    elif table_type == "DipoleRMSE":
        table.field_names = [
            "config_type",
            "RMSE dipole / eA / atom",
            "relative dipole RMSE %",
        ]
    elif table_type == "DensityDipoleRMSE":
        table.field_names = [
            "config_type",
            "RMSE dipole / eA / atom",
            "relative dipole RMSE %",
            "RMSE DMA / e A^l", 
            "rel DMA %",
        ]
    elif table_type == "EnergyDensityDipoleRMSE":
        table.field_names = [
            "config_type",
            "RMSE E / meV / atom",
            "RMSE F / meV / A",
            "relative F RMSE %",
            "RMSE DMA / e A^l",
            "RMSE dipole / eA / atom",
            "relative dipole RMSE %",
            "polarizability / me A^2 / V",
        ]
    elif table_type == "EnergyDipolePotentialsRMSE":
        table.field_names = [
            "config_type",
            "RMSE E / meV / atom",
            "RMSE F / meV / A",
            "relative F RMSE %",
            "RMSE dipole / eA / atom",
            "relative dipole RMSE %",
            "RMSE ESP / mV",
            "relative ESP RMSE %",
        ]
    # add new tables here...
    full_rmse = {}  # its columns follow from the metrics of all data sets

    for name in sorted(all_data_loaders, key=mace_table_custom_key):
        data_loader = all_data_loaders[name]
        logging.info(f"Evaluating {name} ...")
        _, metrics = evaluate(
            model,
            model_eval_wrapper=model_eval_wrapper,
            ema=None,
            loss_fn=loss_fn,
            data_loader=data_loader,
            device=device,
        )
        if distributed:
            torch.distributed.barrier()
        del data_loader
        torch.cuda.empty_cache()
        
        if hasattr(model, "batch_positions"):
            del model.batch_positions
        if log_wandb:
            wandb_log_dict = {
                name
                + "_final_rmse_e_per_atom": metrics["rmse_e_per_atom"]
                * 1e3,  # meV / atom
                name + "_final_rmse_f": metrics["rmse_f"] * 1e3,  # meV / A
                name + "_final_rel_rmse_f": metrics["rel_rmse_f"],
            }
            wandb.log(wandb_log_dict)

        if table_type == "FullRMSE":
            full_rmse[name] = metrics
            continue

        # catch missing metrics
        all_metric_name = [
            "rmse_e_per_atom",
            "rmse_f",
            "rel_rmse_f",
            "rmse_dma",
            "rel_rmse_dma",
            "rmse_charges",
            "rmse_local_dipoles",
            "rmse_mu_per_atom",
            "rel_rmse_mu",
            "rmse_esp",
            "rel_rmse_esp",
            "rmse_polarizability_per_atom",
        ]
        for metric_name in all_metric_name:
            if metric_name not in metrics:
                metrics[metric_name] = "not found"
                continue
            if not ("rel" in metric_name):
                metrics[metric_name] = f"{1000 * metrics[metric_name]:.2f}"
            else:
                metrics[metric_name] = f"{metrics[metric_name]:.2f}"
        
        # add new tables here...
        if table_type == "DensityCoefficientsRMSE":
            table.add_row(
                [
                    name,
                    metrics['rmse_dma'],
                    metrics['rel_rmse_dma'],
                    metrics['rmse_charges'],
                    metrics['rmse_local_dipoles'],
                ]
            )
        elif table_type == "DensityEnergyRMSE":
            table.add_row(
                [
                    name,
                    metrics['rmse_e_per_atom'],
                    metrics['rmse_f'],
                    metrics['rel_rmse_f'],
                    metrics['rmse_dma'],
                ]
            )
        elif table_type == "PerAtomRMSE":
            table.add_row(
                [
                    name,
                    metrics['rmse_e_per_atom'],
                    metrics['rmse_f'],
                    metrics['rel_rmse_f'],
                ]
            )
        elif table_type == "DipoleRMSE":
            table.add_row(
                [
                    name,
                    metrics['rmse_mu_per_atom'],
                    metrics['rel_rmse_mu'],
                ]
            )
        elif table_type == "DensityDipoleRMSE":
            table.add_row(
                [
                    name,
                    metrics['rmse_mu_per_atom'],
                    metrics['rel_rmse_mu'],
                    metrics['rmse_dma'],
                    metrics['rel_rmse_dma'],
                ]
            )
        elif table_type == "EnergyDensityDipoleRMSE":
            table.add_row(
                [
                    name,
                    metrics['rmse_e_per_atom'],
                    metrics['rmse_f'],
                    metrics['rel_rmse_f'],
                    metrics['rmse_dma'],
                    metrics['rmse_mu_per_atom'],
                    metrics['rel_rmse_mu'],
                    metrics['rmse_polarizability_per_atom'],
                ]
            )
        elif table_type == "EnergyDipolePotentialsRMSE":
            table.add_row(
                [
                    name,
                    metrics['rmse_e_per_atom'],
                    metrics['rmse_f'],
                    metrics['rel_rmse_f'],
                    metrics['rmse_mu_per_atom'],
                    metrics['rel_rmse_mu'],
                    metrics['rmse_esp'],
                    metrics['rel_rmse_esp'],
                ]
            )
        # add new tables here...

    if table_type == "FullRMSE":
        table.add_column("config_type", list(full_rmse))
        for target, column, _, _, keys in full_rmse_targets(loss_fn, *full_rmse.values()):
            table.add_column("RMSE " + column, [thousandths(metrics, keys, 2) for metrics in full_rmse.values()])
            if target == "F":
                table.add_column("relative F RMSE %",
                                 [f"{metrics.get('rel_rmse_f', float('nan')):.2f}" for metrics in full_rmse.values()])
    return table


def largest_errors(errors, names, count=5):
    """The frames of the largest errors, in thousandths and as share of the squared error, and the RMSE of the rest."""
    worst = np.argsort(-np.abs(errors))[:count]
    shares = 100 * errors**2 / max((errors**2).sum(), 1e-300)
    text = ", ".join(f"{names[i]}: {1e3 * errors[i]:+.0f} ({shares[i]:.0f}%)" for i in worst)
    rest = np.delete(errors, worst)
    if len(rest):
        text += f"; RMSE of the other {len(rest)} frames {1e3 * compute_rmse(rest):.1f}"
    return text


class ResponseErrors:
    """Validation errors, label - model, over the batches of evaluate, of the targets of FullRMSE that it does not have
    itself: the Fermi level, vacuum potential, work function, band gap and edges, density of states, magnetic moment,
    magnetic forces, quasi-Fermi level splitting and Fourier fields, and the frames of the largest errors."""

    def __init__(self, model, loss_fn):
        self.elements = [chemical_symbols[z] for z in model.atomic_numbers.tolist()]
        self.smearing_widths = fourier_smearing_widths(loss_fn)
        self.errors, self.names, self.fourier = defaultdict(list), defaultdict(list), defaultdict(list)

    def add(self, batch, output):
        num_atoms = batch.ptr[1:] - batch.ptr[:-1]
        # every frame by its energy label and composition, such as '-134.5194 O10Si4'
        counts = scatter_sum(batch.node_attrs, batch.batch, dim=0, dim_size=batch.num_graphs).round().long()
        names = [f"{energy:.4f} " + "".join(f"{element}{n}" for element, n in zip(self.elements, row) if n)
                 for energy, row in zip(batch.energy.tolist(), counts.tolist())]

        def keep(key, errors, observed):
            self.errors[key].append(errors[observed])
            self.names[key] += [name for name, kept in zip(names, observed.tolist()) if kept]

        def labelled(key):
            return batch[key + "_weight"] > 0.0

        if output.get("energy") is not None:
            keep("energy", (batch.energy - output["energy"]) / num_atoms, num_atoms > 0)
        for key in ("fermi_level", "vacuum_potential", "band_gap"):
            if output.get(key) is not None:
                keep(key, batch[key] - output[key], labelled(key))
        if output.get("vacuum_potential") is not None:
            keep("work_function", batch.vacuum_potential - batch.fermi_level - output["vacuum_potential"]
                 + output["fermi_level"], labelled("vacuum_potential") & labelled("fermi_level"))
        if output.get("band_gap") is not None:
            # the band edges of DFT lie half its band gap below and above its Fermi level
            keep("vbm_cbm", torch.stack((batch.fermi_level - 0.5 * batch.band_gap - output["valence_band_maximum"],
                                         batch.fermi_level + 0.5 * batch.band_gap - output["conduction_band_minimum"]),
                                        -1), labelled("band_gap") & labelled("fermi_level"))
        if output.get("quasi_fermi_level_splitting") is not None:
            # dE/dX of the excited frames
            keep("quasi_fermi_level_splitting", batch.quasi_fermi_level_splitting.reshape(-1)
                 - output["quasi_fermi_level_splitting"].reshape(-1),
                 labelled("quasi_fermi_level_splitting") & (batch.excited_electrons.reshape(-1) != 0.0))
        if output.get("magnetic_forces") is not None:
            # -dE/dm at the moments of DFT
            errors = (batch.magnetic_forces - output["magnetic_forces"])[labelled("magnetic_forces")[batch.batch]]
            self.errors["magnetic_forces"].append(errors.reshape(-1))
        if output.get("dos_electrons") is not None:
            squares, observed = dos_squared_errors(batch, output)
            keep("dos", squares.sqrt(), observed & labelled("dos"))
        for key, widths in self.smearing_widths.items():
            if output.get(key) is not None and batch[key].numel():
                for width, errors in zip(widths, spectral_errors(batch, output, key, widths)):
                    self.fourier[f"rmse_{key}_{width:g}A"].append(errors[labelled(key)])
                if key == "fourier_magnetization_density":
                    # the total moment of the label, its mode k = 0
                    volume = torch.linalg.det(batch.cell.reshape(-1, 3, 3)).abs()
                    moment = (fourier_label(batch, output, key)[0][:, 0, 0] * volume
                              / int(output["k_vectors_grid_shape"].prod()))
                    keep("magnetic_moment", (moment - output["magnetic_moment"]) / num_atoms, labelled(key))

    def results(self):
        metrics = {name: float(np.sqrt(to_numpy(torch.cat(squares)).mean())) for name, squares in self.fourier.items()}
        for key, errors in self.errors.items():
            errors = to_numpy(torch.cat(errors))
            if not len(errors):
                continue
            if key != "energy":
                metrics[f"mae_{key}"] = compute_mae(errors)
                metrics[f"rmse_{key}"] = compute_rmse(errors)
                metrics[f"q95_{key}"] = compute_q95(errors)
            if key in LARGEST_ERRORS:
                metrics[f"largest_{key}"] = largest_errors(errors, self.names[key])
        return metrics
