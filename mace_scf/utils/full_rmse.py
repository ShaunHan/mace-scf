"""The error table FullRMSE: the validation errors of everything that the loss trains or that the frames have labels of."""
import logging

import numpy as np
import torch
from ase.data import chemical_symbols
from mace.tools.scatter import scatter_sum
from mace.tools.torch_tools import to_numpy
from mace.tools.utils import compute_mae, compute_q95, compute_rmse

from mace_scf.electrostatics.loss import (
    FourierError,
    FourierMagnetizationDensityError,
    dos_squared_errors,
    fourier_label,
    spectral_errors,
)

# targets of the FullRMSE epoch line and error table: name, column, unit, digits, metric of evaluate (in thousandths
# of its unit) and the loss terms that train it. Energy and forces are always shown, every other target where the
# frames have its label or a loss trains it. No loss trains the band edges (None): they are shown where the frames
# have a Fermi level and a band gap.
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


def fourier_smearing_widths(loss_fn):
    """Smearing widths (A) at which each Fourier field is validated: those of its loss, else 0 A (raw); a
    magnetization density at the default widths of its loss."""
    losses = getattr(loss_fn, "loss_fns", {})
    return {key: list(losses[key].smearing_widths) if isinstance(losses.get(key), FourierError) else untrained
            for key, untrained in (("fourier_density", [0.0]), ("fourier_potential", [0.0]),
                                   ("fourier_magnetization_density",
                                    list(FourierMagnetizationDensityError.smearing_widths)))}


def full_rmse_targets(loss_fn, *metrics):
    """Targets of FULL_RMSE that the loss trains or one of the metrics holds: (name, column, unit, digits, keys)."""
    terms, widths, shown = set(getattr(loss_fn, "loss_fns", {})), fourier_smearing_widths(loss_fn), []
    for name, column, unit, digits, metric, needs in FULL_RMSE:
        label = "/".join(f"{w:g}" for w in widths.get(metric, ()))
        keys = [f"rmse_{metric}_{w:g}A" for w in widths[metric]] if metric in widths else [metric]
        held = metric != "rmse_total_charge" and any(isinstance(m.get(key), float) for m in metrics for key in keys)
        if needs == () or terms & set(needs or ()) or held:
            shown.append((f"{name}({label} A)" if label else name, column.format(label), unit, digits, keys))
    return shown


def thousandths(metrics, key, digits):
    value = metrics.get(key)
    return f'{float("nan") if value is None or isinstance(value, str) else 1e3 * float(value):.{digits}f}'


def full_rmse_lines(valid_loss, metrics, epoch, loss_fn):
    """The FullRMSE epoch line, then the frames of the largest errors for the debug log: (logging level, text)."""
    values = ", ".join(f'RMSE_{name}={"/".join(thousandths(metrics, key, digits) for key in keys)} {unit}'
                       for name, _, unit, digits, keys in full_rmse_targets(loss_fn, metrics))
    lines = [(logging.INFO, f"Epoch {epoch}: loss={valid_loss:.4f}, {values}")]
    for name, key in (("the energy per atom", "largest_energy"), ("the Fermi level", "largest_fermi_level"),
                      ("the work function", "largest_work_function"), ("the band gap", "largest_band_gap"),
                      ("the quasi-Fermi level splitting", "largest_quasi_fermi_level_splitting")):
        if metrics.get(key):
            lines.append((logging.DEBUG, f"Largest validation errors of {name}, label - model (meV) and share of "
                                         f"the squared error: {metrics[key]}"))
    return lines


def frame_names(batch, numbers):
    """Every frame of a batch by its energy label and composition, such as '-134.5194 O10Si4'."""
    energies = batch.energy.detach().cpu().numpy() if batch.energy is not None else np.full(batch.num_graphs, np.nan)
    if numbers is None:
        return [f"{energy:.4f}" for energy in energies]
    counts = scatter_sum(batch.node_attrs, batch.batch, dim=0, dim_size=batch.num_graphs)
    counts = to_numpy(counts).round().astype(int)
    return [f"{energy:.4f} " + "".join(f"{chemical_symbols[int(z)]}{n}" for z, n in zip(numbers, row) if n)
            for energy, row in zip(energies, counts)]


def largest_errors(delta, names, count=5):
    """The frames of the largest errors, label - model in thousandths and share of the squared error, and the RMSE of
    the other frames."""
    delta = np.ravel(delta)
    worst = np.argsort(-np.abs(delta))[:count]
    rest = np.delete(delta, worst)
    text = ", ".join(f"{names[i]}: {1e3 * delta[i]:+.0f} ({100 * delta[i]**2 / max((delta**2).sum(), 1e-300):.0f}%)"
                     for i in worst)
    if len(rest):
        text += f"; RMSE of the other {len(rest)} frames {1e3 * np.sqrt(np.mean(rest**2)):.1f}"
    return text


class ResponseErrors:
    """Validation errors of the Fermi level, vacuum potential, work function, band edges, density of states, magnetic
    moment, magnetic forces, quasi-Fermi level splitting and Fourier fields over the batches of evaluate, and the frames
    of the largest errors."""

    def __init__(self, model, loss_fn):
        self.numbers = getattr(model, "atomic_numbers", None)
        self.smearing_widths = fourier_smearing_widths(loss_fn)
        self.deltas = {key: [] for key in ("energy", "fermi_level", "vacuum_potential", "work_function", "band_gap",
                                           "vbm_cbm", "dos", "magnetic_moment", "magnetic_forces",
                                           "quasi_fermi_level_splitting")}
        self.frames = {key: [] for key in ("energy", "fermi_level", "work_function", "band_gap",
                                           "quasi_fermi_level_splitting")}
        self.fourier = {}

    def add(self, batch, output):
        names = frame_names(batch, self.numbers)
        num_atoms = batch.ptr[1:] - batch.ptr[:-1]

        def keep(key, delta, observed):
            self.deltas[key].append(delta[observed])
            if key in self.frames:
                self.frames[key] += [name for name, kept in zip(names, observed.tolist()) if kept]
        if output.get("energy") is not None and batch.energy is not None:
            observed = torch.ones_like(batch.energy, dtype=torch.bool)
            keep("energy", (batch.energy - output["energy"]) / num_atoms, observed)
        if output.get("fermi_level") is not None and batch.fermi_level is not None:
            keep("fermi_level", batch.fermi_level - output["fermi_level"], batch.fermi_level_weight > 0.0)
        if output.get("vacuum_potential") is not None:
            observed = batch.vacuum_potential_weight > 0.0
            keep("vacuum_potential", batch.vacuum_potential - output["vacuum_potential"], observed)
            keep("work_function", batch.vacuum_potential - batch.fermi_level - output["vacuum_potential"]
                 + output["fermi_level"], observed & (batch.fermi_level_weight > 0.0))
        if output.get("band_gap") is not None:
            observed = batch.band_gap_weight > 0.0
            keep("band_gap", batch.band_gap - output["band_gap"], observed)
            # the band edges of DFT lie half its band gap below and above its Fermi level
            edges = batch.fermi_level[:, None] + 0.5 * batch.band_gap[:, None] * batch.band_gap.new_tensor([-1.0, 1.0])
            keep("vbm_cbm", edges - torch.stack((output["valence_band_maximum"], output["conduction_band_minimum"]),
                                                -1), observed & (batch.fermi_level_weight > 0.0))
        if output.get("quasi_fermi_level_splitting") is not None:
            # dE/dX of the excited frames that have its label
            observed = (batch.quasi_fermi_level_splitting_weight > 0.0) & (batch.excited_electrons.reshape(-1) != 0.0)
            keep("quasi_fermi_level_splitting", batch.quasi_fermi_level_splitting.reshape(-1)
                 - output["quasi_fermi_level_splitting"].reshape(-1), observed)
        if output.get("magnetic_forces") is not None:
            # -dE/dm of the frames with this label, at the moments of DFT
            held = (batch.magnetic_forces_weight > 0.0)[batch.batch]
            errors = (batch.magnetic_forces - output["magnetic_forces"])[held]
            self.deltas["magnetic_forces"].append(errors.reshape(-1))
        if output.get("dos_electrons") is not None:
            squares, observed = dos_squared_errors(batch, output)
            keep("dos", squares.sqrt(), observed & (batch.dos_weight > 0.0))
        key = "fourier_magnetization_density"
        if output.get(key) is not None and batch[key].numel():
            # the total moment of the label, its mode k = 0
            volume = torch.linalg.det(batch.cell.reshape(-1, 3, 3)).abs()
            moment = fourier_label(batch, output, key)[0][:, 0, 0] * volume / int(output["k_vectors_grid_shape"].prod())
            keep("magnetic_moment", (moment - output["magnetic_moment"]) / num_atoms, batch[key + "_weight"] > 0.0)
        for key, widths in self.smearing_widths.items():
            if output.get(key) is not None and batch[key].numel():
                observed = batch[key + "_weight"] > 0.0
                for width, errors in zip(widths, spectral_errors(batch, output, key, widths)):
                    self.fourier.setdefault(f"rmse_{key}_{width:g}A", []).append(errors[observed])

    def results(self):
        metrics = {}
        for key, deltas in self.deltas.items():
            delta = to_numpy(torch.cat(deltas)) if deltas else np.zeros(0)
            if not len(delta):
                continue
            if key != "energy":
                metrics[f"mae_{key}"] = compute_mae(delta)
                metrics[f"rmse_{key}"] = compute_rmse(delta)
                metrics[f"q95_{key}"] = compute_q95(delta)
            if key in self.frames:
                metrics[f"largest_{key}"] = largest_errors(delta, self.frames[key])
        for name, errors in self.fourier.items():
            metrics[name] = float(np.sqrt(to_numpy(torch.cat(errors)).mean()))
        return metrics
