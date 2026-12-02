#!/usr/bin/env python3
"""Constant potential MD of Pt(111) in water with MACE-VOLT at N_RUNS potentials U*, evenly spaced from U_MIN to U_MAX
vs SHE, all from ATOMS_FILE (the start of run_nvt_md.py) and in parallel.

Each run holds V* = 4.44 V + U* - DELTA_Q0 between the electrode and the counter charge sheet with NVTPhiLangevin
(Deissenbeck et al., PRL 126, 136803, Eq. 7). DELTA_Q0 = <Delta phi_vac-cc>_0 of the fixed Q = 0 run sets the SHE scale,
one value for all runs. The runs differ only in V* and the random seed.
Each run writes OUTPUT_ROOT/U_<U*>/md.csv and md.traj; a later start continues every run from its own md.traj. At the
end, per run: <Q>, <U> and the capacitance var(Q)/kT; over all runs: the fit <Q> = C (U* - U_PZC).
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
import numpy as np
from ase import units
from ase.constraints import FixCom
from ase.io import read
from ase.io.trajectory import Trajectory

# ------------------------------ user settings ------------------------------ #
MODEL_FILE = '/fs/cephfs/data/qm_inorganics/shuang/electrocatalysis/Pt_111/ml_training/final_training_3/models/fit_0_stage4.model'
ATOMS_FILE = 'PtOH_111_md_init.xyz'             # the same start as run_nvt_md.py
OUTPUT_ROOT = 'nvtphi_md'
U_MIN, U_MAX, N_RUNS = 0.30, 0.50, 10          # V vs SHE: the target potentials U*
DELTA_Q0 = 3.627                                # V: <Delta phi_vac-cc>_0 of the fixed Q = 0 run (nvt_md, 100-514 ps)
MAX_WORKERS = N_RUNS                            # Workers share one visible GPU.
DEVICE, DTYPE, ENABLE_CUEQ = 'cuda', 'float64', True
CAPACITANCE, TAUPHI_FS = 0.05, 100.0            # C0 (e/V, whole cell) and tau set only the charge relaxation.
TEMPERATURE_K, TIMESTEP_FS, FRICTION_PER_FS = 300.0, 0.5, 0.01
EQUILIBRATION_PS, PRODUCTION_PS = 100.0, 900.0  # 1000 ps = 2e6 steps per run
SAMPLE_INTERVAL, TRAJECTORY_INTERVAL, SEED = 20, 1000, 7777
MAX_CHARGE_E = 1.0                              # Stop a run if |Q| exceeds it: the model has left its range.
SHE_ABSOLUTE_V = 4.44                           # absolute SHE potential (Trasatti, IUPAC)
# -------------------------------------------------------------------------- #
COLUMNS = ['step', 'time_ps', 'charge_e', 'temperature_K', 'energy_eV', 'work_function_eV', 'fermi_level_eV',
           'vacuum_potential_V', 'dE_dQ_V', 'drop_V', 'U_SHE_V']


def jackknife(x, blocks=10):
    """Mean of x and its jackknife error over contiguous blocks."""
    parts = np.array_split(np.arange(len(x)), blocks)
    leave = np.array([np.delete(x, part).mean() for part in parts])
    return [float(x.mean()), float(np.sqrt((blocks-1)/blocks*((leave-leave.mean())**2).sum()))]


def calculator():
    import torch
    from mace_scf.calculators.potential_response import MACEPotentialResponse
    torch.set_num_threads(1)
    return MACEPotentialResponse(model_path=MODEL_FILE, device=DEVICE, default_dtype=DTYPE, constant_potential=True,
                                 enable_cueq=ENABLE_CUEQ)


def simulate(k, voltage, directory):
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from mace_scf.md import NVTPhiLangevin
    traj_path, csv_path = directory/'md.traj', directory/'md.csv'
    resume = traj_path.exists() and len(Trajectory(traj_path)) > 0
    atoms = read(traj_path if resume else ATOMS_FILE, index=-1)
    step = int(atoms.info['md_step']) if resume else 0
    info = atoms.info

    def plane(name):
        return float(info[f'{name}_fraction'] if f'{name}_fraction' in info else info[f'{name}_zfrac'])

    charge = float(info.get('total_charge', 0.))  # Q of the electrode, compensated by the sheet, -Q
    atoms.info = {'counter_charge_width': float(info.get('counter_charge_width', 1.)),
                  'counter_charge_fraction': plane('counter_charge'),
                  'dipole_correction_fraction': plane('dipole_correction'),
                  'total_charge': charge, 'counter_charge': -charge}
    atoms.set_constraint(FixCom())    # the thermostat noise would move the cell against the sheet and dipole planes
    if not atoms.get_momenta().any():
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE_K, rng=np.random.default_rng([SEED, k]))
        Stationary(atoms)
    atoms.calc = calculator()
    dyn = NVTPhiLangevin(atoms, TIMESTEP_FS*units.fs, temperature_K=TEMPERATURE_K, friction=FRICTION_PER_FS/units.fs,
                         cell_voltage=voltage, C0=CAPACITANCE, tauphi=TAUPHI_FS*units.fs, fixcm=False,
                         rng=np.random.default_rng([SEED, k, step]))
    dyn.nsteps = step
    kept = [line for line in csv_path.read_text().splitlines()[1:] if int(line.split(',')[0]) <= step] if resume else []
    csv_path.write_text('\n'.join([','.join(COLUMNS)]+kept)+'\n')
    print(f'run {k}: V* = {voltage:.4f} V from MD step {step}', flush=True)
    with ExitStack() as stack:
        stream = stack.enter_context(csv_path.open('a', buffering=1))
        trajectory = stack.enter_context(Trajectory(traj_path, 'a'))
        last = step if resume else -1

        def record():
            nonlocal last
            n = dyn.nsteps
            if n <= last:
                return                          # ASE also observes the first step of a run
            last, r, q = n, atoms.calc.results, dyn.electrode_charge
            if abs(q) > MAX_CHARGE_E:
                raise RuntimeError(f'Stopped at step {n}: |Q| = {abs(q):.3f} e exceeds MAX_CHARGE_E')
            phi, v = float(r['work_function']), float(r['cell_voltage'])
            stream.write(','.join(f'{x:.10g}' for x in (
                n, n*TIMESTEP_FS/1000., q, atoms.get_temperature(), float(r['energy']), phi,
                float(r['fermi_level']), float(r['vacuum_potential']), v, phi-v, phi-SHE_ABSOLUTE_V))+'\n')
            if n % TRAJECTORY_INTERVAL == 0:
                atoms.info['md_step'] = n
                trajectory.write(atoms)

        dyn.attach(record, interval=SAMPLE_INTERVAL)
        record()
        dyn.run(max(round((EQUILIBRATION_PS+PRODUCTION_PS)*1000/TIMESTEP_FS)-step, 0))


def run_one(k, voltage, directory):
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
                simulate(k, voltage, directory)
            except Exception:
                traceback.print_exc()
                raise
    finally:
        lock.unlink(missing_ok=True)
    return k


def summary(root, runs):
    atoms = read(ATOMS_FILE)
    kT, uc = units.kB*TEMPERATURE_K, 1602.176634/np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))
    rows = []
    for run in runs:
        path = root/run['folder']/'md.csv'
        if not path.exists():
            continue
        d = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True, invalid_raise=False))
        d = d[d['time_ps'] > EQUILIBRATION_PS]
        if len(d) < 20:
            continue
        q, u = jackknife(d['charge_e']), jackknife(d['U_SHE_V'])
        rows.append(dict(run, samples=len(d), charge_e=q, U_SHE_V=u, capacitance_e_per_V=float(d['charge_e'].var()/kT),
                         dE_dQ_minus_target_V=float(d['dE_dQ_V'].mean()-run['V_target_V'])))
        print(f'U* = {run["U_target_V"]:+.4f} V (V* = {run["V_target_V"]:.4f} V), {len(d)} samples: <Q> = '
              f'{q[0]:+.4f} +- {q[1]:.4f} e ({q[0]*uc:+.2f} microC/cm2), <U> = {u[0]:+.4f} +- {u[1]:.4f} V, '
              f'<dE/dQ> - V* = {rows[-1]["dE_dQ_minus_target_V"]:+.4f} V, var(Q)/kT = '
              f'{rows[-1]["capacitance_e_per_V"]:.3f} e/V = {rows[-1]["capacitance_e_per_V"]*uc:.1f} microF/cm2',
              flush=True)
    result = dict(DELTA_Q0_V=DELTA_Q0, runs=rows)
    if len(rows) >= 4:
        x = np.array([r['U_target_V'] for r in rows])
        y, s = np.array([r['charge_e'] for r in rows]).T
        (c, a), cov = np.polyfit(x, y, 1, w=1/np.maximum(s, 1e-6), cov='unscaled')
        pzc = -a/c
        error = np.sqrt(cov[1, 1]/c**2+a**2*cov[0, 0]/c**4-2*a*cov[0, 1]/c**3)
        result.update(U_PZC_SHE_V=[float(pzc), float(error)], capacitance_e_per_V=[float(c), float(np.sqrt(cov[0, 0]))])
        print(f'Fit <Q> = C (U* - U_PZC) over {len(rows)} runs: U_PZC = {pzc:.4f} +- {error:.4f} V vs SHE, '
              f'C = {c:.3f} e/V = {c*uc:.1f} microF/cm2', flush=True)
    (root/'summary.json').write_text(json.dumps(result, indent=1))


def main():
    root = Path(OUTPUT_ROOT)
    root.mkdir(exist_ok=True)
    runs = [dict(U_target_V=float(u), V_target_V=float(SHE_ABSOLUTE_V+u-DELTA_Q0), folder=f'U_{u:+.3f}')
            for u in np.linspace(U_MIN, U_MAX, N_RUNS)]
    for k, run in enumerate(runs):
        print(f'run {k}: U* = {run["U_target_V"]:+.4f} V vs SHE, V* = {run["V_target_V"]:.4f} V -> '
              f'{root/run["folder"]}', flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, N_RUNS), mp_context=mp.get_context('spawn')) as pool:
        jobs = {pool.submit(run_one, k, run['V_target_V'], str(root/run['folder'])): k for k, run in enumerate(runs)}
        for job in as_completed(jobs):
            try:
                job.result()
                print(f'run {jobs[job]}: complete', flush=True)
            except Exception as error:
                failures.append(jobs[job])
                print(f'run {jobs[job]}: failed: {error}', flush=True)
    summary(root, runs)
    if failures:
        raise SystemExit(f'Failed runs: {failures}; see their run.log')


if __name__ == '__main__':
    main()
