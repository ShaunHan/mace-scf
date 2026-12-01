#!/usr/bin/env python3
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

# ------------------------------ user settings ------------------------------ #
ATOMS_FILE = "IrO2OH_110_oer_init_0_49.xyz"
FRAME = -1                    # Frame of ATOMS_FILE to start from.
MODEL_FILE = "fit_0_best_wf_final.model"
TARGET_U_SHE = 1.60           # V vs SHE: the thermopotentiostat holds V* = 4.44 V + U* - SHE_OFFSET.
SHE_OFFSET = None             # V: <Delta phi_vac-cc> at Q = 0, fixed for the whole run. None makes this run the fixed
                              # zero charge run that measures it.
# The dipole correction plane and the counter charge sheet, as fractions along the slab's non-periodic axis;
# None takes them from the frame, else places them as in the reference data: the dipole plane in the middle of the
# largest vacuum gap, the sheet 6 A above the outermost electrode atom (metal and the O bound to it).
DIPOLE_CORRECTION_FRACTION = None
COUNTER_CHARGE_FRACTION = None
COUNTER_CHARGE_WIDTH = 1.0    # Gaussian sigma of the sheet in Angstrom.
RELAX_FS = 500.0              # At Q = 0 first.

TEMPERATURE_K = 300.0
TIMESTEP_FS = 0.5
FRICTION_PER_FS = 0.01
TAUPHI_FS = 100.0
CAPACITANCE = 0.05            # C0 in e/V for the whole cell; sets the charge relaxation rate only.
STEPS = 10000                 # Production steps after the relaxation.
MAX_CHARGE_E = 1.0            # Stop if |Q| exceeds it: the model has left its range.
SEED = 7777

DEVICE = "cuda"
TRAJECTORY = "nvtphi.traj"
LOGFILE = "nvtphi.log"
LOGINTERVAL = 10
# -------------------------------------------------------------------------- #

def plane(source, name, value):
    """A plane of the slab as a fraction along its non-periodic axis: the setting, else the frame's name or the
    collector's key of that axis, else the placement of the reference data."""
    axis = int(np.flatnonzero(~source.pbc)[0])
    for candidate in (value, source.info.get(name), source.info.get(name.replace("_fraction", f"_{'xyz'[axis]}frac"))):
        if candidate is not None:
            return float(candidate)
    f = source.get_scaled_positions()[:, axis]
    s = np.sort(f)
    gaps = np.diff(np.append(s, s[0]+1.))
    cut = (s[np.argmax(gaps)]+.5*gaps.max()) % 1.         # the middle of the largest vacuum gap
    if name == "dipole_correction_fraction":
        return float(cut)
    f = (f-cut) % 1.                                       # continuous across the vacuum
    metal = ~np.isin(source.numbers, [1, 8])
    electrode = metal | ((source.numbers == 8) & (source.get_all_distances(mic=True)[:, metal] < 2.3).any(axis=1))
    side = 1. if f[~electrode].mean() > f[electrode].mean() else -1.   # the water side
    normal = np.cross(*np.delete(source.cell.array, axis, axis=0))
    height = abs(source.cell[axis]@normal)/np.linalg.norm(normal)
    edge = f[electrode].max() if side > 0 else f[electrode].min()
    return float((cut+edge+side*6./height) % 1.)          # 6 A above the outermost electrode atom


def prepare_frame(source):
    """The slab at Q = 0 with its dipole correction plane and counter charge sheet."""
    atoms = source.copy()
    atoms.calc = None
    atoms.info = {"total_charge": 0., "counter_charge": 0., "counter_charge_width": COUNTER_CHARGE_WIDTH,
                  "dipole_correction_fraction": plane(source, "dipole_correction_fraction", DIPOLE_CORRECTION_FRACTION),
                  "counter_charge_fraction": plane(source, "counter_charge_fraction", COUNTER_CHARGE_FRACTION)}
    return atoms


def main() -> None:
    from mace_scf.calculators.potential_response import MACEPotentialResponse
    from mace_scf.md import NVTPhiLangevin

    for path in (ATOMS_FILE, MODEL_FILE):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    zero_charge = SHE_OFFSET is None
    rng = np.random.default_rng(SEED)
    atoms = prepare_frame(read(ATOMS_FILE, index=FRAME))
    atoms.calc = MACEPotentialResponse(model_path=MODEL_FILE, device=DEVICE, default_dtype="float64",
                                       constant_potential=True)
    MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE_K, rng=rng)
    Stationary(atoms)
    ZeroRotation(atoms)
    relax = int(round(RELAX_FS/TIMESTEP_FS))
    dyn = NVTPhiLangevin(atoms=atoms, timestep=TIMESTEP_FS*units.fs, temperature_K=TEMPERATURE_K,
                         friction=FRICTION_PER_FS/units.fs, target_potential=TARGET_U_SHE,
                         she_offset=0. if zero_charge else SHE_OFFSET, C0=CAPACITANCE, tauphi=TAUPHI_FS*units.fs,
                         trajectory=TRAJECTORY, logfile=LOGFILE, loginterval=LOGINTERVAL, rng=rng)
    axis = int(np.flatnonzero(~atoms.pbc)[0])
    cut, sheet = atoms.info["dipole_correction_fraction"], atoms.info["counter_charge_fraction"]
    z = (atoms.get_scaled_positions(wrap=True)[:, axis]-cut) % 1.
    print(f"Fractions above the dipole correction plane: atoms {z.min():.3f}..{z.max():.3f}, sheet "
          f"{(sheet-cut) % 1.:.3f}")

    zero = []

    def status() -> None:
        r, q = atoms.calc.results, dyn.electrode_charge
        print(f"step={dyn.nsteps:7d} T={atoms.get_temperature():6.1f} K Q={q:+.4f} e V={r['cell_voltage']:.4f} "
              f"{'' if zero_charge else f'V*={dyn.target_cell_voltage:.4f} '}WF={r['work_function']:.4f} "
              f"U={r['electrode_potential_she']:+.4f} Delta={r['she_offset']:.4f}", flush=True)
        if abs(q) > MAX_CHARGE_E:
            raise RuntimeError(f"|Q| = {abs(q):.3f} e exceeds MAX_CHARGE_E: the model has left its range")
        if zero_charge and dyn.nsteps > relax:
            zero.append((r["she_offset"], r["electrode_potential_she"]))

    dyn.attach(status, interval=LOGINTERVAL)
    dyn.frozen = True
    dyn.run(relax)
    dyn.frozen = zero_charge
    dyn.run(STEPS)
    if zero:
        delta, potential = np.mean(zero, axis=0)
        print(f"At Q = 0 the run sampled <Delta> = {delta:.5f} V and <U> = {potential:+.4f} V vs SHE over "
              f"{len(zero)} records: give <Delta> as SHE_OFFSET.")
    elif dyn.sampled_potential is not None:
        print(f"At V* = {dyn.target_cell_voltage:.5f} V the run sampled <U> = {dyn.sampled_potential:+.4f} V vs SHE "
              f"(target {TARGET_U_SHE:+.4f} V), with <Delta> = {dyn.sampled_offset:.5f} V over "
              f"{dyn.sampled_time/units.fs:.0f} fs.")


if __name__ == "__main__":
    main()
