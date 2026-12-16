#!/usr/bin/env python3
"""Constant potential DFT-MD of Pt(111) in water with VASP: run RUN_INDEX of run_nvtphi_md.py (P2), with VASP in place
of MACE-VOLT. Start and continue with: python dft_nvtphi_md_run.py RUN_INDEX

VASP runs the MD (Langevin, MDALGO = 3) and its Python plug-in holds the potential, as in the thermopotentiostat
examples of github.com/eisenforschung/VASP-Python. The plug-in is the counter charge sheet and slab correction of
scripts/dft_runs.py (local_potential, force_and_stress), with P2's wall on the water. At the end of every MD step
(occupancies) it moves the electrode charge Q by one step of P2's thermopotentiostat (Deissenbeck et al., PRL 126,
136803), and NELECT with it. It holds P2's voltage, V = -mu/e - dE/dQ_cc: mu is the Fermi level of VASP and dE/dQ_cc
the derivative of the plug-in energy with respect to the counter charge. Both runs hold V* = 4.44 V + U* - <Delta>,
Delta = WF - eV: P2 with the model's <Delta> (DELTA_Q0), this run with VASP's, averaged over its first ALIGN_PS and
then fixed (SHE_OFFSET = None).

Every step adds a row to dft_md_<RUN_INDEX>/md.csv, and every TRAJECTORY_INTERVAL steps a frame to md.xyz, the INPUT
of dft_runs.py for training labels. A VASP job runs STEPS_PER_JOB steps in job_<k>; the next continues from its CONTCAR
(positions and velocities), WAVECAR and potentiostat.json (steps done, Q and its move in the last step, <Delta>). The
CONTCAR holds the last step done, so the next job first repeats it; that step is recorded once. VASP writes the WAVECAR
when it ends a job. A job stopped during its MD (wall time) keeps the WAVECAR it started from, many steps older than its
CONTCAR, and the SCF diverges from it: the next job then starts its electrons from atoms, as the first job.

A job is not continued if VASP did not converge the electrons of one of its MD steps or stopped it with an error (both
are in its OUTCAR): such a job leaves a CONTCAR and a potentiostat.json of steps with wrong forces. The run then goes
on from the last job before it, and md.csv and md.xyz lose the steps after that job. The script names every job it
does not continue. If this happens to a job of its own, the script stops and does not repeat the job by itself.
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.calculators.vasp import Vasp
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

# ------------------------------ user settings ------------------------------ #
DIR_NAME = '/gpfs/projects/qm_inorganics/electrocatalysis/Pt_111/dft_nvtphi_md'
RUN_INDEX = int(sys.argv[1])                    # the P2 run: its start frame and U*
ATOMS_FILE = f'{DIR_NAME}/PtOH_111_mdstart_0_19.xyz'            # P2's start frames
OUTPUT = f'{DIR_NAME}/dft_md_{RUN_INDEX}'
U_MIN, U_MAX, N_RUNS = 0.28, 0.78, 20           # V vs SHE: P2's ladder of U*
SHE_OFFSET = None                               # V: None: <Delta> of the first ALIGN_PS; 3.65: P2's own V*
ALIGN_PS = 1.0                                  # ps
CAPACITANCE, TAUPHI_FS = 0.05, 100.0            # as P2
TEMPERATURE_K, TIMESTEP_FS, FRICTION_PER_FS = 300.0, 0.5, 0.01      # as P2
WALL_GAP, WALL_K = 6.0, 10.0                    # as P2: A, eV/A^2, a wall above the water of the start frame
SEED = 7777                                     # as P2
TOTAL_STEPS, STEPS_PER_JOB = 20000, 1000        # 10 ps; NSW of one VASP job
TRAJECTORY_INTERVAL = 20                        # steps between the frames of md.xyz
COMMAND = 'env PYTHONPATH="$VASP_PLUGIN_PYTHONPATH" mpirun -x PYTHONPATH vasp_std'
SHE_ABSOLUTE_V = 4.44                           # absolute SHE potential (Trasatti, IUPAC)
# -------------------------------------------------------------------------- #
# make_vasp_calculator of scripts/dft_runs.py for a slab with the plug-in, run as Langevin MD.
INCAR = dict(xc='rpbe', encut=550, algo='fast', ibrion=0, isif=2, ncore=16, ediff=1e-6, kpar=10, isym=0, amix=0.1, bmix=0.5,
             amin=0.01, lmaxmix=4, maxmix=40, lreal='auto', ismear=-1, sigma=0.1, ivdw=11, prec='normal', ispin=1, nelm=300,
             nelmin=4, lwave=True, lasph=True, lcharg=False, lvtot=False, lvhar=True, ldipol=False, idipol=0, efield=0.,
             mdalgo=3, potim=TIMESTEP_FS, tebeg=TEMPERATURE_K, command=COMMAND,
             custom={'plugins/local_potential': '.TRUE.', 'wrt_potential': 'hartree ionic',
                     'plugins/force_and_stress': '.TRUE.', 'lvacpotav': '.FALSE.', 'plugins/occupancies': '.TRUE.'})

def start():
    """P2's start of run RUN_INDEX, moved as dft_runs.py moves a frame (dipole plane at 0.5), and the geometry of the
    plug-in."""
    frames = read(ATOMS_FILE, index=':')
    atoms = frames[RUN_INDEX % len(frames)].copy()
    info = atoms.info

    def plane(name):
        return float(info[f'{name}_fraction'] if f'{name}_fraction' in info else info[f'{name}_zfrac'])

    if not atoms.get_momenta().any():
        # P2's velocities: its FixCom removes the drift of these, so Stationary keeps their temperature.
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE_K, rng=np.random.default_rng([SEED, RUN_INDEX]))
        Stationary(atoms, preserve_temperature=False)
    origin = (plane('dipole_correction') + .5) % 1.
    wall = atoms.positions[np.isin(atoms.numbers, [1, 8]), 2].max() + WALL_GAP
    geometry = dict(slab_axis=2, counter_charge_zfrac=(plane('counter_charge') - origin) % 1.,
                    counter_charge_width=float(info.get('counter_charge_width', 1.)),
                    wall_zfrac=float((wall / atoms.cell[2, 2] - origin + .5) % 1. - .5), wall_k=WALL_K)
    charge = float(info.get('total_charge', 0.))
    atoms.info, atoms.pbc = {}, True
    atoms.set_constraint()
    atoms.positions -= origin * atoms.cell[2]
    atoms.positions -= np.floor(atoms.get_scaled_positions(wrap=False)[:, 2] + .5)[:, None] * atoms.cell[2]
    return atoms, geometry, charge


def ended(job):
    """VASP ended the job: the timing at the end of its OUTCAR."""
    with open(job / 'OUTCAR', 'rb') as stream:
        stream.seek(max(0, stream.seek(0, 2) - 100000))
        return b'General timing and accounting' in stream.read()


def sound(job):
    """VASP converged the electrons of every MD step of the job and did not stop it with an error: its OUTCAR holds
    neither message. A job stopped by the wall time is sound."""
    marks, last = (b'EDIFF was not reached', b'I REFUSE TO CONTINUE'), b''
    with open(job / 'OUTCAR', 'rb') as stream:
        while block := stream.read(1 << 26):
            if any(mark in last[-32:] + block for mark in marks):
                return False
            last = block
    return True


def keep_steps(root, steps):
    """md.csv and md.xyz keep the MD steps before `steps`: later rows and frames are of jobs that are not continued."""
    table, frames = root / 'md.csv', root / 'md.xyz'
    if table.is_file():
        lines = table.read_text().splitlines(keepends=True)
        kept = lines[:1] + [line for line in lines[1:] if line.endswith('\n') and int(line.split(',')[0]) < steps]
        if len(kept) < len(lines):
            (root / 'md.csv.tmp').write_text(''.join(kept))
            (root / 'md.csv.tmp').replace(table)
    if frames.is_file():
        lines = frames.read_text().splitlines(keepends=True)
        kept, first = [], 0
        while first < len(lines):
            last = first + int(lines[first]) + 2
            if (last <= len(lines) and lines[last - 1].endswith('\n')
                    and int(lines[first + 1].split('md_step=')[1].split()[0]) < steps):
                kept += lines[first:last]
            first = last
        if len(kept) < len(lines):
            (root / 'md.xyz.tmp').write_text(''.join(kept))
            (root / 'md.xyz.tmp').replace(frames)


def main():
    root = Path(OUTPUT)
    root.mkdir(exist_ok=True)
    first, geometry, charge = start()
    target = float(np.linspace(U_MIN, U_MAX, N_RUNS)[RUN_INDEX])
    while True:
        jobs = sorted(root.glob('job_*'))
        done = [job for job in jobs if (job / 'potentiostat.json').is_file()]    # jobs that finished an MD step
        while done and not sound(done[-1]):
            print(f'{done.pop()} is not continued: VASP did not converge the electrons of one of its MD steps or '
                  f'stopped it with an error', flush=True)
        if done:
            state = json.loads((done[-1] / 'potentiostat.json').read_text())
            atoms = read(done[-1] / 'CONTCAR')
            if not atoms.has('momenta'):
                raise RuntimeError('This ASE does not read the velocities of CONTCAR')
            keep_steps(root, state['step'])
        else:
            state = dict(step=0, charge=charge, mean_offset=0. if SHE_OFFSET is None else float(SHE_OFFSET),
                         averaged=0, aligned=SHE_OFFSET is not None)
            atoms = first
            for name in ('md.csv', 'md.xyz'):
                (root / name).unlink(missing_ok=True)
        if state['step'] >= TOTAL_STEPS:
            return
        job = root / f'job_{len(jobs):03d}'
        job.mkdir()
        # The WAVECAR of that job, if VASP ended it. A later job that stopped before its first MD step still holds it.
        waves = [later / 'WAVECAR' for later in jobs[jobs.index(done[-1]):]] if done and ended(done[-1]) else []
        waves = [path for path in waves if path.is_file() and path.stat().st_size]
        restart = bool(waves)
        if restart:
            waves[0].replace(job / 'WAVECAR')
        kpts = np.maximum(1, np.rint(np.linalg.norm(np.linalg.inv(atoms.cell.array).T, axis=1) / .025)).astype(int)
        kpts[2] = 1                                                     # dft_runs.py's k points for a slab
        steps = min(STEPS_PER_JOB, TOTAL_STEPS - state['step'])
        # A CONTCAR holds the last step done, so VASP's first step after it repeats that step: one step more.
        nsw = steps + bool(done)
        seed = int(np.random.default_rng([SEED, RUN_INDEX, state['step'], 2]).integers(900000000))  # VASP's thermostat
        calc = Vasp(**INCAR, kpts=kpts, nsw=nsw, directory=str(job), random_seed=[seed, 0, 0],
                    langevin_gamma=[FRICTION_PER_FS * 1000.] * len(set(atoms.get_chemical_symbols())),
                    istart=int(restart), icharg=0 if restart else 2, nelmdl=0 if restart else -12)
        calc.initialize(atoms)
        neutral = float(calc.default_nelect_from_ppp())
        # NELECT = neutral - Q as in dft_runs.py. NBANDS stays VASP's default at Q = 0, so every job reads the last
        # WAVECAR whatever its charge.
        calc.set(nelect=neutral - state['charge'],
                 nbands=max(round(neutral + 2) // 2 + max(len(atoms) // 2, 3), int(.6 * neutral)))
        settings = dict(geometry, target_potential=target, alignment_fs=ALIGN_PS * 1000., capacitance=CAPACITANCE,
                        tauphi_fs=TAUPHI_FS, temperature_K=TEMPERATURE_K, timestep_fs=TIMESTEP_FS, seed=SEED,
                        run_index=RUN_INDEX, trajectory_interval=TRAJECTORY_INTERVAL, she_absolute_V=SHE_ABSOLUTE_V,
                        repeat=bool(done), **{key: value for key, value in state.items() if key != 'charge'})
        (job / 'vasp_plugin.py').write_text(f'C = {settings!r}\n' + PLUGIN)
        print(f'run {RUN_INDEX}, U* = {target:+.4f} V vs SHE: MD steps {state["step"]} to {state["step"] + steps} in '
              f'{job}', flush=True)
        atoms.calc = calc
        atoms.get_potential_energy()
        if not (job / 'potentiostat.json').is_file():
            raise RuntimeError(f'{job}: VASP ran no MD step through the occupancies plug-in')
        if not sound(job):
            raise RuntimeError(f'{job}: VASP did not converge the electrons of one of its MD steps. The job is not '
                               f'continued: a new start of this script goes on from the job before it')


# The counter charge plug-in of scripts/dft_runs.py for MD (positions and NELECT change every step), with P2's wall
# and thermopotentiostat. C, its settings and state, is written above it.
PLUGIN = r'''
import json
import os
from pathlib import Path

import numpy as np

K = 1.0 / 0.005526349406  # eV Angstrom / e^2.
KB = 8.617330337217213e-05  # eV/K, the ase.units.kB of P2
_geometry = None
_last = {}
_step = C["step"]


def geometry(c):
    """Unit Gaussian sheet on the FFT grid, its potential and the slab sawtooth; the cell and the sheet are fixed."""
    global _geometry
    if _geometry is None:
        axis = C["slab_axis"]
        cell = np.asarray(c.lattice_vectors)
        inverse = np.linalg.inv(cell)
        normal = inverse[:, axis] / np.linalg.norm(inverse[:, axis])
        length = cell[axis] @ normal
        volume = abs(np.linalg.det(cell))
        shape = np.asarray(c.charge_density).shape
        center = np.zeros(3)
        center[axis] = C["counter_charge_zfrac"]
        modes = np.stack(np.meshgrid(*[np.fft.fftfreq(n, 1. / n) if j == axis else [0.]
                                       for j, n in enumerate(shape)], indexing="ij"), -1)
        k = 2 * np.pi * modes @ inverse.T
        k2 = (k * k).sum(-1)
        unit = np.exp(-0.5 * C["counter_charge_width"]**2 * k2 - 2j * np.pi * modes @ center) / volume
        if shape[axis] % 2 == 0:
            unit[modes[..., axis] == -(shape[axis] // 2)] = 0.0  # no Nyquist mode
        phi = np.zeros_like(unit)
        np.divide(-K * unit, k2, out=phi, where=k2 > 0)
        size = np.prod(unit.shape)
        z = np.arange(shape[axis]) / shape[axis]
        ramp = ((z + 0.5) % 1.0 - 0.5) * length
        ramp[np.isclose(z, 0.5, rtol=0, atol=1e-12)] = 0.0
        broadcast = [1, 1, 1]
        broadcast[axis] = shape[axis]
        ramp = ramp.reshape(broadcast)
        pcc = volume * np.mean(np.fft.ifftn(size * unit).real * ramp)
        self_energy = -0.5 * volume * np.vdot(unit, phi).real
        # Exact Fourier sums at the ions over the modes the Gaussian retains.
        keep = np.abs(unit.reshape(-1)) * volume > np.exp(-36.)
        valence = np.asarray(c.ZVAL)[np.asarray(c.ion_types, dtype=int)]
        _geometry = (axis, normal, length, volume, ramp, np.fft.ifftn(size * phi).real, pcc, self_energy, valence,
                     modes.reshape(-1, 3)[keep], k.reshape(-1, 3)[keep], phi.reshape(-1)[keep])
    return _geometry


def correction(c):
    """Counter charge q = -Q, sawtooth slope, added potential, energy correction, dE/dQ_cc and the Fourier phases of
    the ions, at the density and ions of c."""
    axis, normal, length, volume, ramp, phi_cc, pcc, self_energy, valence, modes, k, phi = geometry(c)
    q = float(c.NELECT) - float(valence.sum())
    positions = np.asarray(c.positions)
    phase = np.exp(2j * np.pi * positions @ modes.T)
    phi_ion = (phase @ phi).real
    zion = ((positions[:, axis] + 0.5) % 1 - 0.5) * length
    density = np.asarray(c.charge_density)
    planar = density.mean(axis=tuple(j for j in range(3) if j != axis))
    p = float(valence @ zion - np.mean(planar * ramp.reshape(-1)))
    total_dipole = p + q * pcc
    slope = -K * total_dipole / volume
    delta = q * phi_cc + slope * ramp
    # Complete VASP's electron contribution with the ionic, source self-energy
    # and density-dependent dipole double-counting terms.
    energy = (-valence @ (q * phi_ion + slope * zion) + q * q * self_energy
              - 0.5 * K / volume * total_dipole**2 + K / volume * total_dipole * q * pcc)
    # dE/dQ_cc: the energy of a unit counter charge in the potential of the electrons, the point ions, the counter
    # charge and the slab correction (Hellmann-Feynman).
    dE_dQcc = np.mean(density * phi_cc) - valence @ phi_ion + 2 * q * self_energy - slope * pcc
    return q, slope, delta, float(energy), float(dE_dQcc), phase


def vacuum_potential(planar, fractions, length):
    """The vacuum potential of collect_vasp_data.py: the planar potential averaged over the field-free planes between
    the dipole plane (0.5) and 3 A above the outermost atom."""
    n = len(planar)
    below = (0.5 - np.arange(n) / n) % 1.0 * length
    top = np.min((0.5 - fractions) % 1.0) * length
    gradient = (np.roll(planar, -1) - np.roll(planar, 1)) / (2 * length / n)
    vacuum = (below > length / n) & (below < top - 3.0) & (np.abs(gradient) < 0.1)
    return float(planar[vacuum].mean()) if vacuum.any() else float("nan")


def local_potential(constants, additions):
    q, _, delta, energy, dE_dQcc, _ = correction(constants)
    additions.total_potential += delta
    additions.total_energy += energy
    # Kept for the end of the MD step: Q, dE/dQ_cc, the vacuum potential of LOCPOT and the frame.
    axis, length = C["slab_axis"], geometry(constants)[2]
    planar = (np.asarray(constants.hartree_potential) + np.asarray(constants.ion_potential) + delta).mean(
        axis=tuple(j for j in range(3) if j != axis))
    positions = np.array(constants.positions)
    positions[:, axis] = (positions[:, axis] + 0.5) % 1.0 - 0.5  # the slab in one piece, as dft_runs.py places it
    _last.update(charge=-q, dE_dQcc=dE_dQcc, vacuum=vacuum_potential(planar, positions[:, axis], length),
                 frame=(np.array(constants.lattice_vectors), positions,
                        np.asarray(constants.atomic_numbers)[np.asarray(constants.ion_types, dtype=int)]))


def force_and_stress(constants, additions):
    axis, normal, length, volume, ramp, phi_cc, pcc, self_energy, valence, modes, k, phi = geometry(constants)
    q, slope, _, _, _, phase = correction(constants)
    grad_ion = (phase @ (1j * k * phi[:, None])).real
    additions.forces += valence[:, None] * (q * grad_ion + slope * normal)
    # P2's wall: a spring of wall_k on every H and O above the wall plane.
    height = ((np.asarray(constants.positions)[:, axis] + 0.5) % 1 - 0.5 - C["wall_zfrac"]) * length
    water = np.isin(np.asarray(constants.atomic_numbers)[np.asarray(constants.ion_types, dtype=int)], (1, 8))
    additions.forces -= C["wall_k"] * np.where(water, np.maximum(height, 0.), 0.)[:, None] * normal


def occupancies(constants, additions):
    """P2's thermopotentiostat at the end of the MD step: Q' = Q - C0 (V - V*) (1 - g) + sqrt(kT C0 (1 - g^2)) xi,
    g = exp(-dt/tau), V = -mu/e - dE/dQ_cc, V* = 4.44 V + U* - <Delta>; NELECT follows Q."""
    global _step
    if C["repeat"]:
        # The first step of a job that continues from a CONTCAR repeats the last step of the job before, at its Q: it
        # is recorded, so it only repeats that step's move of Q. A state of the script of 8 December has no dq: its Q
        # is the one after that move.
        C["repeat"] = False
        additions.NELECT -= C.get("dq", 0.)
        return
    mu, charge, vacuum = float(constants.EFERMI), _last["charge"], _last["vacuum"]
    if not np.isfinite(vacuum):
        raise ValueError("No field-free vacuum above the slab")
    voltage, work_function = -mu - _last["dE_dQcc"], vacuum - mu
    if not C["aligned"]:
        # <Delta>: the mean of Delta over the steps so far, fixed once it spans alignment_fs.
        C["averaged"] += 1
        C["mean_offset"] += (work_function - voltage - C["mean_offset"]) / C["averaged"]
        C["aligned"] = C["averaged"] * C["timestep_fs"] >= C["alignment_fs"] - 0.5 * C["timestep_fs"]
    target = C["she_absolute_V"] + C["target_potential"] - C["mean_offset"]
    decay = np.exp(-C["timestep_fs"] / C["tauphi_fs"])
    noise = np.random.default_rng([C["seed"], C["run_index"], _step, 1]).standard_normal()
    dq = (-C["capacitance"] * (voltage - target) * (1 - decay)
          + np.sqrt(KB * C["temperature_K"] * C["capacitance"] * (1 - decay**2)) * noise)
    additions.NELECT -= dq
    step, _step = _step, _step + 1
    Path("potentiostat.tmp").write_text(json.dumps(dict(step=_step, charge=charge, dq=dq, mean_offset=C["mean_offset"],
                                                        averaged=C["averaged"], aligned=C["aligned"])))
    os.replace("potentiostat.tmp", "potentiostat.json")
    new = not Path("../md.csv").exists()
    with open("../md.csv", "a") as stream:
        if new:
            stream.write("step,time_ps,charge_e,work_function_eV,fermi_level_eV,vacuum_potential_V,dE_dQ_V,drop_V,"
                         "U_SHE_V\n")
        row = [step, step * C["timestep_fs"] / 1000., charge, work_function, mu, vacuum, voltage,
               work_function - voltage, work_function - C["she_absolute_V"]]
        stream.write(",".join(f"{x:.10g}" for x in row) + "\n")
    if step % C["trajectory_interval"] == 0:
        cell, fractions, numbers = _last["frame"]
        header = ('Lattice="' + " ".join(f"{x:.10f}" for x in cell.ravel()) + '" Properties=Z:I:1:pos:R:3 '
                  f'pbc="T T F" md_step={step} total_charge={charge:.10g} counter_charge={-charge:.10g} '
                  f'counter_charge_zfrac={C["counter_charge_zfrac"]:.10g} '
                  f'counter_charge_width={C["counter_charge_width"]:.10g} dipole_correction_zfrac=0.5')
        with open("../md.xyz", "a") as stream:
            stream.write(f"{len(numbers)}\n{header}\n" + "".join(
                f"{z} {x:.10f} {y:.10f} {w:.10f}\n" for z, (x, y, w) in zip(numbers, fractions @ cell)))
'''


if __name__ == '__main__':
    main()
