#!/usr/bin/env python3
"""Fixed charge DFT-MD of Pt(111) in water with VASP: the neutral cell, whose mean potential is the potential of zero
charge, from the start frame and velocities of run RUN_INDEX of dft_nvtphi_md_run.py. Start and continue with:
python dft_nvt_md_run.py RUN_INDEX

VASP runs the Langevin MD (MDALGO = 3) of dft_nvtphi_md_run.py without a plug-in: the cell stays neutral, and its
dipole correction and vacuum potential (LVACPOTAV) are those of a neutral slab in scripts/dft_runs.py. A VASP job runs
STEPS_PER_JOB steps in job_<k>; the next continues from the CONTCAR (positions and velocities) and WAVECAR of the last
job that finished a step. The CONTCAR holds the last step done, so the next job first repeats it; that step is recorded
once. VASP writes the WAVECAR when it ends a job. A job stopped during its MD (wall time) keeps the WAVECAR it started
from, many steps older than its CONTCAR, and the SCF diverges from it: the next job then starts its electrons from
atoms, as the first job. Before every job, md.csv (a row per step: the Fermi level and vacuum potential of the OUTCAR,
the work function and U vs SHE) and md.xyz (a frame every TRAJECTORY_INTERVAL steps, the INPUT of dft_runs.py) are
written again from the OUTCARs of all jobs.
"""
import re
import sys
from pathlib import Path

import numpy as np
from ase.calculators.vasp import Vasp
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

# ------------------------------ user settings ------------------------------ #
DIR_NAME = '/gpfs/projects/qm_inorganics/electrocatalysis/IrO2_110/dft_md'
RUN_INDEX = int(sys.argv[1])                    # start frame and velocities of this run of dft_nvtphi_md_run.py
ATOMS_FILE = f'{DIR_NAME}/PtOH_111_mdstart_0_19.xyz'            # P2's start frames
OUTPUT = f'{DIR_NAME}/dft_nvt_md_{RUN_INDEX}'
TEMPERATURE_K, TIMESTEP_FS, FRICTION_PER_FS = 300.0, 0.5, 0.01      # as P2
SEED = 7777                                     # as P2
TOTAL_STEPS, STEPS_PER_JOB = 20000, 1000        # 10 ps; NSW of one VASP job
TRAJECTORY_INTERVAL = 20                        # steps between the frames of md.xyz
COMMAND = 'mpirun vasp_std'
SHE_ABSOLUTE_V = 4.44                           # absolute SHE potential (Trasatti, IUPAC)
# -------------------------------------------------------------------------- #
# The INCAR of dft_nvtphi_md_run.py, with the dipole correction and vacuum potential of a neutral slab in dft_runs.py.
INCAR = dict(xc='rpbe', encut=550, algo='fast', ibrion=0, isif=2, ncore=16, ediff=1e-6, kpar=10, isym=0, amix=0.1, bmix=0.5,
             amin=0.01, lmaxmix=4, maxmix=40, lreal='auto', ismear=-1, sigma=0.1, ivdw=11, prec='normal', ispin=1, nelm=300,
             nelmin=4, lwave=True, lasph=True, lcharg=False, lvtot=False, lvhar=True, ldipol=True, idipol=3,
             dipol=[0., 0., 0.], efield=0., mdalgo=3, potim=TIMESTEP_FS, tebeg=TEMPERATURE_K, command=COMMAND,
             custom={'lvacpotav': '.TRUE.'})
MD_STEP = re.compile(r'\s*-+\s*Iteration\s+\d+\(\s*1\)')      # OUTCAR: the first electronic step of an MD step


def start():
    """P2's start of run RUN_INDEX, moved as dft_runs.py moves a frame (dipole plane at 0.5)."""
    frames = read(ATOMS_FILE, index=':')
    atoms = frames[RUN_INDEX % len(frames)].copy()
    info = atoms.info
    plane = float(info['dipole_correction_fraction'] if 'dipole_correction_fraction' in info
                  else info['dipole_correction_zfrac'])
    if not atoms.get_momenta().any():
        # P2's velocities: its FixCom removes the drift of these, so Stationary keeps their temperature.
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE_K, rng=np.random.default_rng([SEED, RUN_INDEX]))
        Stationary(atoms, preserve_temperature=False)
    origin = (plane + .5) % 1.
    atoms.info, atoms.pbc = {}, True
    atoms.set_constraint()
    atoms.positions -= origin * atoms.cell[2]
    atoms.positions -= np.floor(atoms.get_scaled_positions(wrap=False)[:, 2] + .5)[:, None] * atoms.cell[2]
    return atoms


def ended(job):
    """VASP ended the job: the timing at the end of its OUTCAR."""
    with open(job / 'OUTCAR', 'rb') as stream:
        stream.seek(max(0, stream.seek(0, 2) - 100000))
        return b'General timing and accounting' in stream.read()


def md_steps(job, natoms):
    """Fermi level, vacuum potential above the water (LVACPOTAV, upper side; nan if VASP printed none in that step)
    and positions of every MD step that VASP finished in a job."""
    steps, step = [], None
    if not (job / 'OUTCAR').is_file():
        return steps
    with open(job / 'OUTCAR') as stream:
        for line in stream:
            if MD_STEP.match(line):
                step = dict(vacuum=np.nan)
                steps.append(step)
            elif step is None:
                continue
            elif line.startswith(' E-fermi :'):
                step['fermi'] = float(line.split()[2])
            elif 'vacuum level on the upper side and lower side of the slab' in line:
                step['vacuum'] = float(line.split()[-2])
            elif 'TOTAL-FORCE (eV/Angst)' in line:
                next(stream)
                step['positions'] = np.array([next(stream).split()[:3] for _ in range(natoms)], dtype=float)
            elif 'total energy   ETOTAL' in line:
                step['done'] = True
    return [step for step in steps if step.get('done')]


def record(root, jobs, natoms):
    """md.csv and md.xyz from the OUTCARs of all jobs; the jobs that finished a new step and the steps done."""
    done, step = [], 0
    with open(root / 'md.csv', 'w') as table, open(root / 'md.xyz', 'w') as trajectory:
        table.write('step,time_ps,work_function_eV,fermi_level_eV,vacuum_potential_V,U_SHE_V\n')
        for job in jobs:
            new = md_steps(job, natoms)[bool(done):]     # a job after one with steps first repeats its last step
            if not new:
                continue
            done.append(job)
            poscar = read(job / 'POSCAR')                # VASP's order of the atoms
            cell = poscar.cell.array
            for values in new:
                work_function = values['vacuum'] - values['fermi']
                row = [step, step * TIMESTEP_FS / 1000., work_function, values['fermi'], values['vacuum'],
                       work_function - SHE_ABSOLUTE_V]
                table.write(','.join(f'{x:.10g}' for x in row) + '\n')
                if step % TRAJECTORY_INTERVAL == 0:
                    fractions = values['positions'] @ np.linalg.inv(cell)
                    fractions[:, 2] = (fractions[:, 2] + .5) % 1. - .5     # the slab in one piece, as dft_runs.py
                    header = ('Lattice="' + ' '.join(f'{x:.10f}' for x in cell.ravel()) + '" Properties=Z:I:1:pos:R:3 '
                              f'pbc="T T F" md_step={step} total_charge=0 dipole_correction_zfrac=0.5')
                    trajectory.write(f'{natoms}\n{header}\n' + ''.join(
                        f'{z} {x:.10f} {y:.10f} {w:.10f}\n' for z, (x, y, w) in zip(poscar.numbers, fractions @ cell)))
                step += 1
    return done, step


def main():
    root = Path(OUTPUT)
    root.mkdir(exist_ok=True)
    first = start()
    last = -1
    while True:
        jobs = sorted(root.glob('job_*'))
        done, step = record(root, jobs, len(first))
        if step >= TOTAL_STEPS:
            return
        if step == last:
            raise RuntimeError(f'{jobs[-1]}: VASP finished no MD step')
        last = step
        atoms = first
        if done:
            atoms = read(done[-1] / 'CONTCAR')
            if not atoms.has('momenta'):
                raise RuntimeError('This ASE does not read the velocities of CONTCAR')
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
        steps = min(STEPS_PER_JOB, TOTAL_STEPS - step)
        seed = int(np.random.default_rng([SEED, RUN_INDEX, step, 2]).integers(900000000))  # VASP's thermostat
        # A CONTCAR holds the last step done, so VASP's first step after it repeats that step: one step more.
        atoms.calc = Vasp(**INCAR, kpts=kpts, nsw=steps + bool(done), directory=str(job), random_seed=[seed, 0, 0],
                          langevin_gamma=[FRICTION_PER_FS * 1000.] * len(set(atoms.get_chemical_symbols())),
                          istart=int(restart), icharg=0 if restart else 2, nelmdl=0 if restart else -12)
        print(f'run {RUN_INDEX}, Q = 0: MD steps {step} to {step + steps} in {job}', flush=True)
        atoms.get_potential_energy()


if __name__ == '__main__':
    main()
