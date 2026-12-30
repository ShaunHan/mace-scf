"""Dynamics of a molecule after an excitation, on the excited states of a MACE-VOLT model: Landau-Zener surface hopping.

Every trajectory moves on one of the STATES, and the model gives the energies and the forces of all of them, for all
trajectories in one batch. When the gap between its state and another one of the same spin has passed a minimum, a
trajectory hops with the probability of Belyaev and Lebedev (Phys. Rev. A 84, 014701 (2011)),

    P = exp(-pi/(2 hbar) sqrt(gap^3/gap'')),

gap'' the second derivative of the gap in time: it needs no couplings, only the energies. A hop scales the velocities so
that the total energy stays, and does not happen where the kinetic energy cannot pay for it. Edit the settings below.
"""
from pathlib import Path

import ase.io
import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from mace_scf.calculators.volt import MACEVoltCalculator

MODEL = "MACE_VOLT.model"
START_XYZ = "start.xyz"  # Every frame starts one trajectory, all of one molecule, with its momenta if it has them.
OUT = "surface_hopping"  # OUT.csv: the share of the trajectories in every state; OUT.xyz: their geometries.
# S0, S1 and S2. T1, {"excited_electrons": 1, "total_magnetic_moment": 2}, is of another spin and not reached here.
STATES = [{}, {"excited_electrons": 1}, {"excited_electrons": 1, "excited_state": 2}]
START_STATE = 1  # Of STATES, after the excitation.
TIMESTEP = 0.5  # fs
TIME = 200.0  # fs
TEMPERATURE = 300.0  # K, of the momenta of frames without them.
WRITE_EVERY = 10  # Steps between two geometries.
SEED = 7777
DEVICE = "cuda"


def surfaces(calculator, molecules, positions):
    """The energies (trajectories, states) and the forces (trajectories, states, atoms, 3) of all states."""
    frames = []
    for molecule, place in zip(molecules, positions):
        for state in STATES:
            frame = molecule.copy()
            frame.positions = place
            frame.info.update(state)
            frames.append(frame)
    results = calculator.evaluate(frames)
    shape = len(molecules), len(STATES)
    return (np.array([result["energy"] for result in results]).reshape(shape),
            np.array([result["forces"] for result in results]).reshape(*shape, -1, 3))


def main():
    rng = np.random.default_rng(SEED)
    molecules = ase.io.read(START_XYZ, index=":")
    for molecule in molecules:
        molecule.info.setdefault("total_charge", 0.0)
        if not molecule.has("momenta"):
            MaxwellBoltzmannDistribution(molecule, temperature_K=TEMPERATURE, rng=rng)
    calculator = MACEVoltCalculator(MODEL, device=DEVICE)
    everyone, dt = np.arange(len(molecules)), TIMESTEP * units.fs
    hbar = units._hbar * units.J * units.second
    masses = np.array([molecule.get_masses() for molecule in molecules])[..., None]
    positions = np.array([molecule.positions for molecule in molecules])
    velocities = np.array([molecule.get_velocities() for molecule in molecules])
    spins = np.array([state.get("total_magnetic_moment", 0) for state in STATES])
    state = np.full(len(molecules), START_STATE)
    energies, forces = surfaces(calculator, molecules, positions)
    # the energies of the last two steps, and the steps since the last hop of every trajectory
    past, age, rows, frames = [], np.zeros(len(molecules), dtype=int), [], []

    def kinetic():
        return 0.5 * (masses * velocities**2).sum((1, 2))

    for step in range(int(round(TIME / TIMESTEP)) + 1):
        if len(past) == 2:
            before, least, after = (np.abs(e - e[everyone, state][:, None]) for e in (*past, energies))
            passed = (least < before) & (least <= after) & (age >= 2)[:, None] & (spins == spins[state][:, None])
            curvature = np.where(passed, before - 2 * least + after, 1.0) / dt**2
            probability = np.where(passed, np.exp(-0.5 * np.pi / hbar * np.sqrt(least**3 / curvature)), 0.0)
            for k in np.flatnonzero(passed.any(1)):
                target = np.searchsorted(np.cumsum(probability[k]), rng.random())
                if target == len(STATES):
                    continue
                scale = 1 - (energies[k, target] - energies[k, state[k]]) / kinetic()[k]
                if scale >= 0:
                    print(f"{step * TIMESTEP:8.1f} fs  trajectory {k}: state {state[k]} to {target}")
                    velocities[k] *= np.sqrt(scale)
                    state[k], age[k] = target, 0
        total = energies[everyone, state] + kinetic()
        rows.append((step * TIMESTEP, *np.bincount(state, minlength=len(STATES)) / len(state), total.mean()))
        if step % WRITE_EVERY == 0:
            for k, molecule in enumerate(molecules):
                frame = molecule.copy()
                frame.positions = positions[k]
                frame.set_velocities(velocities[k])
                frame.info.update(trajectory=k, time_fs=step * TIMESTEP, state=int(state[k]), energies=energies[k])
                frames.append(frame)
        velocities += 0.5 * dt * forces[everyone, state] / masses
        positions = positions + dt * velocities
        past, age = [*past, energies][-2:], age + 1
        energies, forces = surfaces(calculator, molecules, positions)
        velocities += 0.5 * dt * forces[everyone, state] / masses
    header = ",".join(["time_fs", *(f"state_{k}" for k in range(len(STATES))), "mean_total_energy_eV"])
    np.savetxt(Path(OUT + ".csv"), rows, delimiter=",", header=header, comments="", fmt="%.6f")
    ase.io.write(OUT + ".xyz", frames)


if __name__ == "__main__":
    main()
