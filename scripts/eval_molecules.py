"""Errors of a MACE-VOLT model on molecules: energy, forces (where the frames hold them), HOMO, LUMO and their gap.

    python eval_molecules.py

The frames hold the Fermi level (the middle of HOMO and LUMO) and the band gap (LUMO - HOMO), so that HOMO and LUMO
lie half the gap below and above the Fermi level. Published benchmarks of molecular sets give the mean absolute
error (MAE) of each level, the training log the root mean square error of both levels together (RMSE_VBM_CBM), of
the gap (RMSE_Eg) and of the Fermi level (RMSE_EF). This script prints both measures per quantity for the frames of
FRAMES.
"""
import numpy as np
from ase.io import iread

from mace_scf.calculators.volt import MACEVoltCalculator

MODEL = "models/fit_0_stage5.model"
FRAMES = "QM7b_test.xyz"
DEVICE = "cuda"
ENERGY_KEY = "dft_energy"
FORCES_KEY = "dft_forces"
FERMI_LEVEL_KEY = "dft_fermi_level"
BAND_GAP_KEY = "dft_band_gap"


def main():
    calc = MACEVoltCalculator(MODEL, device=DEVICE, return_band_properties=True)
    errors = {name: [] for name in ("energy per atom", "energy per molecule", "forces", "HOMO", "LUMO", "gap",
                                    "Fermi level")}
    for atoms in iread(FRAMES, index=":", format="extxyz"):
        energy, forces = atoms.info[ENERGY_KEY], atoms.arrays.get(FORCES_KEY)
        fermi, gap = atoms.info[FERMI_LEVEL_KEY], atoms.info[BAND_GAP_KEY]
        atoms.calc = calc
        error = atoms.get_potential_energy()-energy
        results = calc.results
        errors["energy per atom"].append(error/len(atoms))
        errors["energy per molecule"].append(error)
        if forces is not None:
            errors["forces"].extend((results["forces"]-forces).reshape(-1))
        errors["HOMO"].append(results["valence_band_maximum"]-(fermi-0.5*gap))
        errors["LUMO"].append(results["conduction_band_minimum"]-(fermi+0.5*gap))
        errors["gap"].append(results["band_gap"]-gap)
        errors["Fermi level"].append(results["fermi_level"]-fermi)
    print(f"{MODEL} on {len(errors['HOMO'])} frames of {FRAMES} (meV, forces meV/A)")
    for name, values in errors.items():
        if values:
            values = 1e3*np.array(values, dtype=float)
            print(f"  {name:40s} MAE {np.abs(values).mean():8.2f}   RMSE {np.sqrt((values**2).mean()):8.2f}")


if __name__ == "__main__":
    main()
