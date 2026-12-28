"""The atoms and their magnetic moments at a temperature, with a MACE-VOLT model with exchange: the magnetic order
against the temperature, the Curie or Neel temperature, a paramagnetic metal.

The moments m_i are vectors of any direction and length, and one evaluation of the model gives the force -dE/dm_i on
each beside the force on every atom. The atoms follow a Langevin equation, and so do the moments, without inertia,

    dm_i = -dE/dm_i s + noise of the variance 2 s k_B T,    s the MOMENT_STEP,

so that the run visits every (R, m) with the weight exp(-E(R, m)/(k_B T)). Its averages are those of the temperature;
how fast the moments turn is not that of a magnet, whose moments precess. Edit the settings below.
"""
import ase.io
import numpy as np
from ase import units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from mace_scf.calculators.volt import MACEVoltCalculator

MODEL = "MACE_VOLT.model"
START_XYZ = "start.xyz"  # A supercell; it starts from its initial_magmoms, or from the ground state without them.
OUT = "magnetic_temperature"  # OUT.csv: the moments along the run; OUT.xyz: the frames.
TEMPERATURE = 300.0  # K, of the atoms and of the moments.
TIMESTEP = 1.0  # fs
STEPS = 20000
FRICTION = 0.01  # 1/fs, of the atoms.
MOMENT_STEP = 0.05  # Squared Bohr magnetons per eV; larger steps go faster and heat the moments.
WRITE_EVERY = 20  # Steps between two rows and frames.
SEED = 7777
DEVICE = "cuda"


def main():
    rng = np.random.default_rng(SEED)
    atoms = ase.io.read(START_XYZ)
    atoms.info.setdefault("total_charge", 0.0)
    atoms.calc = calculator = MACEVoltCalculator(MODEL, device=DEVICE, relax_moments=False)
    moments = (atoms.get_initial_magnetic_moments() if atoms.has("initial_magmoms")
               else calculator.magnetic_states(atoms)[0]["magmoms"])
    if moments.ndim == 1:
        moments = moments[:, None] * np.array([0.0, 0.0, 1.0])
    # the order that the moments start with, up and down
    order = np.sign(moments @ moments[np.linalg.norm(moments, axis=1).argmax()])[:, None]
    atoms.arrays.pop("initial_magmoms", None)
    if not atoms.has("momenta"):
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE, rng=rng)
    lattice = Langevin(atoms, TIMESTEP * units.fs, temperature_K=TEMPERATURE, friction=FRICTION / units.fs, rng=rng)
    noise = np.sqrt(2 * MOMENT_STEP * units.kB * TEMPERATURE)
    rows, frames = [], []
    for step in range(STEPS + 1):
        atoms.set_initial_magnetic_moments(moments)
        energy, forces = atoms.get_potential_energy(), calculator.results["magnetic_forces"]
        if step % WRITE_EVERY == 0:
            rows.append((step * TIMESTEP, energy, atoms.get_temperature(), np.linalg.norm(moments.mean(0)),
                         np.linalg.norm((order * moments).mean(0)), np.linalg.norm(moments, axis=1).mean()))
            frames.append(atoms.copy())
        lattice.run(1)
        moments = moments + MOMENT_STEP * forces + noise * rng.normal(size=moments.shape)
    # Bohr magnetons per atom: the total moment, that of the atoms counted up and down as they start, and their size
    header = "time_fs,energy_eV,temperature_K,total_moment,ordered_moment,size_of_moments"
    np.savetxt(OUT + ".csv", rows, delimiter=",", header=header, comments="", fmt="%.6f")
    ase.io.write(OUT + ".xyz", frames)


if __name__ == "__main__":
    main()
