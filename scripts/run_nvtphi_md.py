#!/usr/bin/env python3
"""Constant potential MD of Pt(111) in water with MACE-VOLT at N_RUNS potentials U*, evenly spaced from U_MIN to U_MAX
vs SHE, all from ATOMS_FILE (the start of run_nvt_md.py) and in parallel.

Each run holds V* = 4.44 V + U* - DELTA_Q0 between the electrode and the counter charge sheet with NVTPhiLangevin
(Deissenbeck et al., PRL 126, 136803, Eq. 7). DELTA_Q0 = <Delta phi_vac-cc>_0 of the fixed Q = 0 run sets the SHE scale,
one value for all runs. The runs differ only in V* and the random seed.
A wall WALL_GAP above the water of ATOMS_FILE keeps every molecule in the film. Every trajectory frame stores the share
of its charge the electrode holds, electrode_share (see MIN_ELECTRODE_SHARE).
Each run writes OUTPUT_ROOT/U_<U*>/md.csv and md.traj; a later start continues every run from its own md.traj. At the
end, per run: <Q>, <U> and the capacitance var(Q)/kT; over all runs: the fit <Q> = C (U* - U_PZC).
"""
import json
import multiprocessing as mp
import os
import traceback
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np
from ase import units
from ase.constraints import FixCom, Hookean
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
WALL_GAP, WALL_K = 3.0, 10.0                    # A, eV/A^2: a wall above the water film; no molecule leaves it.
MAX_CHARGE_E = 1.0                              # Stop a run if the mean |Q| of the last ps exceeds it.
# The share of its charge the electrode holds, (dWF/dQ)/(dV/dQ) at fixed atoms: 1 while the liquid insulates,
# lower when the liquid takes charge. Stored in every trajectory frame; a run stops below MIN_ELECTRODE_SHARE
# (0 never stops).
MIN_ELECTRODE_SHARE = 0.0
# Closed shells: an atom whose neutral level lies inside its own band gap keeps the electrons its bands hold in
# the neutral cell, so the charge of the cell goes to the electrode and the liquid insulates at every voltage
# (no dielectric breakdown). The neutral cell is the model as trained. False runs the model as trained.
CLOSED_SHELLS = True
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
    from mace_scf.calculators.volt import MACEVoltCalculator
    torch.set_num_threads(1)
    return MACEVoltCalculator(model_path=MODEL_FILE, device=DEVICE, default_dtype=DTYPE, constant_potential=True,
                              enable_cueq=ENABLE_CUEQ, closed_shells=CLOSED_SHELLS)


def charge_check(atoms, step, dq=2.e-3):
    """Stop at dielectric breakdown. While the liquid insulates, the charge stays on the electrode and the vacuum over
    the sheet follows it: dWF/dQ = dV/dQ (Gauss), by central difference at the current Q. Their ratio is the share of
    its charge the electrode holds; it falls when the liquid takes charge."""
    charge, values = float(atoms.info['total_charge']), []
    for q in (charge-dq, charge+dq, charge):               # the last evaluation leaves the calculator at the run's Q
        atoms.info.update(total_charge=q, counter_charge=-q)
        atoms.calc.reset()
        atoms.get_potential_energy(apply_constraint=False)
        values.append((float(atoms.calc.results['cell_voltage']), float(atoms.calc.results['work_function'])))
    (vm, wm), (vp, wp), _ = values
    share = (wp-wm)/(vp-vm)
    # No cell is stiffer than the empty capacitor between the sheet and the nearest atom of the electrode (not H or
    # O), dV/dQ = d/(eps0 A). One that is has no states for its charge: with CLOSED_SHELLS, a model whose electrode
    # atoms have closed shells.
    f = atoms.get_scaled_positions(wrap=False)[~np.isin(atoms.numbers, [1, 8]), 2]
    gap = np.abs((f-atoms.info['counter_charge_fraction']+.5) % 1.-.5).min()
    empty = 180.9513*gap*atoms.cell.volume/np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))**2
    if (vp-vm)/(2*dq) > empty:
        raise RuntimeError(f'Stopped at step {step}: dV/dQ = {(vp-vm)/(2*dq):.1f} V/e at Q = {charge:+.3f} e, stiffer '
                           f'than the empty capacitor ({empty:.1f} V/e): the electrode has no states for its charge '
                           '(with CLOSED_SHELLS, its atoms have closed shells)')
    if share < MIN_ELECTRODE_SHARE:
        raise RuntimeError(f'Stopped at step {step}: dielectric breakdown at Q = {charge:+.3f} e, the electrode holds '
                           f'{share:.0%} of its charge (dWF/dQ = {(wp-wm)/(2*dq):.3f}, dV/dQ = {(vp-vm)/(2*dq):.3f} '
                           'V/e) and the liquid takes the rest')
    return share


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
    # A wall above the film: a molecule that evaporates would cross the vacuum to the back of the slab. Then FixCom:
    # the thermostat noise would move the cell against the wall, the sheet and the dipole plane.
    water = np.flatnonzero(np.isin(atoms.numbers, [1, 8]))
    wall = read(ATOMS_FILE).positions[water, 2].max()+WALL_GAP
    atoms.set_constraint([Hookean(a1=int(i), a2=(0., 0., 1., -wall), k=WALL_K) for i in water]+[FixCom()])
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
        recent = deque(maxlen=max(round(1000./(SAMPLE_INTERVAL*TIMESTEP_FS)), 1))   # the charges of the last ps

        def record():
            nonlocal last
            n = dyn.nsteps
            if n <= last:
                return                          # ASE also observes the first step of a run
            last, r, q = n, atoms.calc.results, dyn.electrode_charge
            recent.append(q)
            if abs(np.mean(recent)) > MAX_CHARGE_E:
                raise RuntimeError(f'Stopped at step {n}: <Q> = {np.mean(recent):+.3f} e over the last ps exceeds '
                                   'MAX_CHARGE_E')
            phi, v = float(r['work_function']), float(r['cell_voltage'])
            stream.write(','.join(f'{x:.10g}' for x in (
                n, n*TIMESTEP_FS/1000., q, atoms.get_temperature(), float(r['energy']), phi,
                float(r['fermi_level']), float(r['vacuum_potential']), v, phi-v, phi-SHE_ABSOLUTE_V))+'\n')
            if n % TRAJECTORY_INTERVAL == 0:
                atoms.info.update(md_step=n, electrode_share=charge_check(atoms, n))
                held = atoms.constraints
                atoms.constraints = []          # frames without the wall and FixCom
                trajectory.write(atoms)
                atoms.constraints = held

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
