#!/usr/bin/env python3
"""Fixed zero charge MD of Pt(111) in water with MACE-VOLT: N_RUNS replicas from ATOMS_FILE, in parallel.

Replica k starts from frame k of ATOMS_FILE (modulo its length) with its own random seed (the Langevin noise, and the
initial velocities when the frame has none); every condition is shared, so the replicas are independent samples of
one ensemble. The electrode and the counter charge sheet carry no charge, so the sheet does not act on the atoms. Its
plane, 6 A above the top Pt layer as stored in the structure file, only marks where the model averages the potential,
<phi>_cc. Every sample records
    the work function        Phi = e phi_vac - mu      (to the field free vacuum above the water),
    the voltage              dE/dQ = e<phi>_cc - mu    (from the electrode to the sheet plane),
    the drop                 Delta phi_vac-cc = (Phi - dE/dQ)/e,
    the electrode potential  U = Phi/e - 4.44 V vs SHE.
and ions, the number of ions in the water (0 while all of it is water, whatever adsorbs).
A wall WALL_GAP above the water of the start frame keeps every molecule in the water.
Replica k writes OUTPUT_ROOT/run_k/md.csv and md.traj; a later start continues every replica from its own md.traj.
At the end: <U>_0 (the PZC of this ensemble), <dE/dQ>_0 and <Delta phi_vac-cc>_0 per replica and over all replicas,
with the error of the pooled mean from the scatter of the replica means, in OUTPUT_ROOT/summary.json. <dE/dQ>_0 and
<Delta phi_vac-cc>_0 are the zero charge voltage and the DELTA_Q0 of run_nvtphi_md.py.
"""
import json
import multiprocessing as mp
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'
# The workers share one GPU, and PyTorch keeps every block a worker once used. Growable segments hold that to the
# memory the worker uses, without fragments, and each worker hands back what it holds unused at every trajectory frame.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np
from ase import units
from ase.constraints import FixCom, Hookean
from ase.data import covalent_radii
from ase.geometry import get_distances
from ase.io import read
from ase.io.trajectory import Trajectory

# ------------------------------ user settings ------------------------------ #
MODEL_FILE = 'fit_0_stage4_Pt.model'
ATOMS_FILE = 'PtOH_111_md_start.xyz'              # MD frames of the DFT set; replica k starts from frame k
OUTPUT_ROOT = 'nvt_md'
N_RUNS = 20
MAX_WORKERS = N_RUNS                               # Workers share one visible GPU.
DEVICE, DTYPE, ENABLE_CUEQ = 'cuda', 'float64', True
TEMPERATURE_K, TIMESTEP_FS, FRICTION_PER_FS = 300.0, 0.5, 0.01
# 150 ps = 3e5 steps, 71 h for 20 runs on one H100 (4,200 steps/h each). The water needs about 25 ps from an
# equilibrated frame (50 ps from a built one). <U>_0 fluctuates by 0.9 V with a memory of 0.9 ps: N_RUNS x
# PRODUCTION_PS = 2.5 ns gives 0.02 V.
EQUILIBRATION_PS, PRODUCTION_PS = 25.0, 125.0
SAMPLE_INTERVAL, TRAJECTORY_INTERVAL, SEED = 20, 1000, 7777
WALL_GAP, WALL_K = 6.0, 10.0                       # A, eV/A^2: a wall above the water; no molecule leaves it.
SHE_ABSOLUTE_V = 4.44                              # absolute SHE potential (Trasatti, IUPAC)
# -------------------------------------------------------------------------- #
COLUMNS = ['step', 'time_ps', 'charge_e', 'temperature_K', 'energy_eV', 'work_function_eV', 'fermi_level_eV',
           'vacuum_potential_V', 'dE_dQ_V', 'drop_V', 'U_SHE_V', 'ions']
AVERAGED = ('U_SHE_V', 'dE_dQ_V', 'drop_V', 'work_function_eV', 'temperature_K')


def jackknife(x, blocks=10):
    """Mean of x and its jackknife error over contiguous blocks."""
    parts = np.array_split(np.arange(len(x)), blocks)
    leave = np.array([np.delete(x, part).mean() for part in parts])
    return [float(x.mean()), float(np.sqrt((blocks-1)/blocks*((leave-leave.mean())**2).sum()))]


def ions(atoms):
    """The number of ions in the water: O bonded to neither the electrode nor another O that do not hold two H, every
    H counted on its nearest O unless it is adsorbed, bonded to the electrode and to no O. Water alone gives 0."""
    z, radii = atoms.numbers, 1.2*covalent_radii[atoms.numbers]
    distances = get_distances(atoms.positions, cell=atoms.cell, pbc=atoms.pbc)[1]
    bonded = (distances < radii[:, None]+radii) & (distances > 0.)
    o = np.flatnonzero(z == 8)
    if not len(o):
        return 0
    h = np.flatnonzero((z == 1) & (bonded[:, o].any(1) | ~bonded[:, ~np.isin(z, [1, 8])].any(1)))
    held = np.bincount(distances[np.ix_(h, o)].argmin(1), minlength=len(o))
    alone = ~bonded[np.ix_(o, np.flatnonzero(z != 1))].any(1)
    return int(((held != 2) & alone).sum())


def calculator():
    import torch
    from mace_scf.calculators.volt import MACEVoltCalculator
    torch.set_num_threads(1)
    return MACEVoltCalculator(model_path=MODEL_FILE, device=DEVICE, default_dtype=DTYPE, constant_potential=True,
                              enable_cueq=ENABLE_CUEQ)


def simulate(k, directory):
    import torch
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    traj_path, csv_path = directory/'md.traj', directory/'md.csv'
    resume = traj_path.exists() and len(Trajectory(traj_path)) > 0
    frames = read(ATOMS_FILE, index=':')
    start = frames[k % len(frames)]
    atoms = read(traj_path, index=-1) if resume else start.copy()
    step = int(atoms.info['md_step']) if resume else 0
    info = atoms.info

    def plane(name):
        return float(info[f'{name}_fraction'] if f'{name}_fraction' in info else info[f'{name}_zfrac'])

    charge = float(info.get('total_charge', 0.))  # Q of the electrode, compensated by the sheet, -Q
    atoms.info = {'counter_charge_width': float(info.get('counter_charge_width', 1.)),
                  'counter_charge_fraction': plane('counter_charge'),
                  'dipole_correction_fraction': plane('dipole_correction'),
                  'total_charge': charge, 'counter_charge': -charge}
    # A wall above the water: a molecule that evaporates would cross the vacuum to the back of the slab. Then FixCom:
    # the thermostat noise would move the cell against the wall, the sheet and the dipole plane.
    water = np.flatnonzero(np.isin(atoms.numbers, [1, 8]))
    wall = start.positions[water, 2].max()+WALL_GAP
    atoms.set_constraint([Hookean(a1=int(i), a2=(0., 0., 1., -wall), k=WALL_K) for i in water]+[FixCom()])
    # One generator for the segment: the seeds [SEED, k] and [SEED, k, 0] give the same numbers, and the first
    # thermostat step would then add the starting velocities once more.
    rng = np.random.default_rng([SEED, k, step])
    if not atoms.get_momenta().any():
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE_K, rng=rng)
        Stationary(atoms)
    atoms.calc = calculator()
    dyn = Langevin(atoms, TIMESTEP_FS*units.fs, temperature_K=TEMPERATURE_K, friction=FRICTION_PER_FS/units.fs,
                   fixcm=False, rng=rng)
    dyn.nsteps = step
    kept = [line for line in csv_path.read_text().splitlines()[1:] if int(line.split(',')[0]) <= step] if resume else []
    csv_path.write_text('\n'.join([','.join(COLUMNS)]+kept)+'\n')
    print(f'replica {k}: frame {k % len(frames)} of {ATOMS_FILE}, Q = {charge} e, wall at {wall:.2f} A, from MD step '
          f'{step}', flush=True)
    with ExitStack() as stack:
        stream = stack.enter_context(csv_path.open('a', buffering=1))
        trajectory = stack.enter_context(Trajectory(traj_path, 'a'))
        last = step if resume else -1

        def record():
            nonlocal last
            n = dyn.nsteps
            if n <= last:
                return                          # ASE also observes the first step of a run
            last, r = n, atoms.calc.results
            phi, v = float(r['work_function']), float(r['cell_voltage'])
            stream.write(','.join(f'{x:.10g}' for x in (
                n, n*TIMESTEP_FS/1000., charge, atoms.get_temperature(), float(r['energy']), phi,
                float(r['fermi_level']), float(r['vacuum_potential']), v, phi-v, phi-SHE_ABSOLUTE_V, ions(atoms)))+'\n')
            if n % TRAJECTORY_INTERVAL == 0:
                atoms.info['md_step'] = n
                held = atoms.constraints
                atoms.constraints = []          # frames without the wall and FixCom
                trajectory.write(atoms)
                atoms.constraints = held
                torch.cuda.empty_cache()

        atoms.get_forces(md=True)
        dyn.attach(record, interval=SAMPLE_INTERVAL)
        record()
        dyn.run(max(round((EQUILIBRATION_PS+PRODUCTION_PS)*1000/TIMESTEP_FS)-step, 0))


def run_one(k, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory/'running.lock'
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))  # One process per output folder.
    except FileExistsError:
        raise RuntimeError(f'{lock} exists: another run is active there, or one was killed; delete it to '
                           'resume') from None
    try:
        with open(directory/'run.log', 'a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                simulate(k, directory)
            except Exception:
                traceback.print_exc()
                raise
    finally:
        lock.unlink(missing_ok=True)
    return k


def summary(root):
    rows = []
    for k in range(N_RUNS):
        path = root/f'run_{k}'/'md.csv'
        if not path.exists():
            continue
        d = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True, invalid_raise=False))
        d = d[d['time_ps'] > EQUILIBRATION_PS]
        if len(d) < 20:
            continue
        rows.append(dict(replica=k, samples=len(d), samples_with_ions=float((d['ions'] > 0).mean()),
                         **{name: jackknife(d[name]) for name in AVERAGED}))
        print(f'replica {k}, {len(d)} samples: <U>_0 = {rows[-1]["U_SHE_V"][0]:.4f} +- {rows[-1]["U_SHE_V"][1]:.4f} V '
              f'vs SHE, <dE/dQ>_0 = {rows[-1]["dE_dQ_V"][0]:.4f} +- {rows[-1]["dE_dQ_V"][1]:.4f} V, '
              f'<Delta phi_vac-cc>_0 = {rows[-1]["drop_V"][0]:.4f} +- {rows[-1]["drop_V"][1]:.4f} V, ions in '
              f'{rows[-1]["samples_with_ions"]:.2%} of the samples', flush=True)
    result = dict(replicas=rows)
    if len(rows) >= 2:
        for name in AVERAGED:
            means = np.array([row[name][0] for row in rows])
            result[name] = [float(means.mean()), float(means.std(ddof=1)/np.sqrt(len(means)))]
        print(f'Fixed Q = 0 over {len(rows)} replicas (error from their scatter):\n'
              f'  <U>_0 = {result["U_SHE_V"][0]:.4f} +- {result["U_SHE_V"][1]:.4f} V vs SHE (PZC of this ensemble)\n'
              f'  <dE/dQ>_0 = {result["dE_dQ_V"][0]:.4f} +- {result["dE_dQ_V"][1]:.4f} V\n'
              f'  <Delta phi_vac-cc>_0 = {result["drop_V"][0]:.4f} +- {result["drop_V"][1]:.4f} V', flush=True)
    (root/'summary.json').write_text(json.dumps(result, indent=1))


def main():
    root = Path(OUTPUT_ROOT)
    root.mkdir(exist_ok=True)
    failures = []
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, N_RUNS), mp_context=mp.get_context('spawn')) as pool:
        jobs = {pool.submit(run_one, k, str(root/f'run_{k}')): k for k in range(N_RUNS)}
        for job in as_completed(jobs):
            try:
                job.result()
                print(f'replica {jobs[job]}: complete', flush=True)
            except Exception as error:
                failures.append(jobs[job])
                print(f'replica {jobs[job]}: failed: {error}', flush=True)
    summary(root)
    if failures:
        raise SystemExit(f'Failed replicas: {failures}; see their run.log')


if __name__ == '__main__':
    main()
