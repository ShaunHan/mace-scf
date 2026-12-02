#!/usr/bin/env python3
"""Constant potential MD of Pt(111) in water with MACE-VOLT at N_RUNS potentials, evenly spaced from the experimental
PZC U_EXP to the PZC <U>_0 of the fixed zero charge run, all from its last frame, in parallel:
    python extract_pzc_q0.py       pzc_q0.json and start_q0.traj from run_md_Pt.py (running or finished)
    python run_nvtphi_md.py
Each run holds V* = 4.44 V + U* - <Delta phi_vac-cc>_0 between the electrode and the counter charge sheet with
NVTPhiLangevin (Deissenbeck et al., PRL 126, 136803, Eq. 7). One <Delta>_0 serves all runs, so the run at U* = <U>_0
holds V* = <dE/dQ>_0. The potentials are stored in OUTPUT_ROOT/plan.json at the first start, and a second start
continues every run from its own trajectory. At the end, per run, it gives <Q>, <U> and the capacitance var(Q)/kT,
and over all runs the fit <Q> = C (U* - U_PZC).
"""
import json
import multiprocessing as mp
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np
from ase import units
from ase.io import read

import run_md_Pt as md   # model, temperature, time step, start frame handling, CSV records and jackknife

# ------------------------------ user settings ------------------------------ #
Q0_JSON, START_FILE = 'pzc_q0.json', 'start_q0.traj'   # from extract_pzc_q0.py
U_EXP = 0.30                      # V vs SHE: experimental PZC of Pt(111), zero-ion limit (see run_nvtphi_md_Pt_2.py)
N_RUNS = 10                       # potentials from U_EXP to <U>_0, evenly spaced, both included
OUTPUT_ROOT = 'nvtphi_md'
MAX_WORKERS = N_RUNS              # workers share one visible GPU
DEVICE, ENABLE_CUEQ = 'cuda:0', True
CAPACITANCE, TAUPHI_FS = 0.05, 100.0              # C0 (e/V, whole cell) and tau set only the charge relaxation.
EQUILIBRATION_PS, PRODUCTION_PS = 250.0, 2000.0
MAX_CHARGE_E = 1.0                # stop a run if |Q| exceeds it: the model has left its range
# -------------------------------------------------------------------------- #


def calculator():
    import torch
    from mace_scf.calculators.potential_response import MACEPotentialResponse
    torch.set_num_threads(1)
    return MACEPotentialResponse(model_path=md.MODEL_FILE, device=DEVICE, default_dtype=md.DTYPE,
                                 constant_potential=True, enable_cueq=ENABLE_CUEQ)


def simulate(k, voltage, output):
    from mace_scf.md import NVTPhiLangevin
    atoms, step = md.start(output, START_FILE)
    atoms.calc = calculator()
    print(f'run {k}: V* = {voltage:.4f} V from MD step {step}', flush=True)
    dyn = NVTPhiLangevin(atoms, md.TIMESTEP_FS*units.fs, temperature_K=md.TEMPERATURE_K,
                         friction=md.FRICTION_PER_FS/units.fs, cell_voltage=voltage, C0=CAPACITANCE,
                         tauphi=TAUPHI_FS*units.fs, fixcm=False, rng=np.random.default_rng([md.SEED, k, step]))

    def guard():
        if abs(dyn.electrode_charge) > MAX_CHARGE_E:
            raise RuntimeError(f'|Q| = {abs(dyn.electrode_charge):.3f} e exceeds MAX_CHARGE_E: the model has left its '
                               'range')

    dyn.attach(guard, interval=md.SAMPLE_INTERVAL)
    md.simulate(dyn, output, step, round((EQUILIBRATION_PS+PRODUCTION_PS)*1000/md.TIMESTEP_FS))


def run_one(k, u_star, voltage, output):
    directory = Path(output).parent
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
                simulate(k, voltage, output)
            except Exception:
                traceback.print_exc()
                raise
    finally:
        lock.unlink(missing_ok=True)
    return k


def summary(plan, cell_area):
    kT, uc, rows = units.kB*md.TEMPERATURE_K, md.UC_PER_CM2/cell_area, []
    for k, (u_star, voltage, output) in enumerate(plan):
        if not Path(f'{output}.csv').exists():
            continue
        d = md.production(output, EQUILIBRATION_PS)
        n = len(d['step'])
        if n < 20:
            continue
        q, u = (md.jackknife(lambda m, x=d[name]: x[m].mean(), n) for name in ('charge_e', 'U_SHE_V'))
        rows.append(dict(run=k, U_target_V=u_star, V_target_V=voltage, samples=n, charge_e=q, U_SHE_V=u,
                         dE_dQ_minus_target_V=float(d['dE_dQ_V'].mean()-voltage),
                         capacitance_e_per_V=float(d['charge_e'].var()/kT)))
        print(f'U* = {u_star:+.4f} V (V* = {voltage:.4f} V), {n} samples: <Q> = {q[0]:+.4f} +- {q[1]:.4f} e '
              f'({q[0]*uc:+.2f} microC/cm2), <U> = {u[0]:+.4f} +- {u[1]:.4f} V, <dE/dQ> - V* = '
              f'{rows[-1]["dE_dQ_minus_target_V"]:+.4f} V, var(Q)/kT = {rows[-1]["capacitance_e_per_V"]:.3f} e/V '
              f'= {rows[-1]["capacitance_e_per_V"]*uc:.1f} microF/cm2', flush=True)
    result = dict(runs=rows, area_A2=cell_area)
    if len(rows) >= 4:
        x = np.array([r['U_target_V'] for r in rows])
        y, s = np.array([r['charge_e'] for r in rows]).T
        (c, a), cov = np.polyfit(x, y, 1, w=1/np.maximum(s, 1e-6), cov='unscaled')
        pzc = -a/c
        error = np.sqrt(cov[1, 1]/c**2+a**2*cov[0, 0]/c**4-2*a*cov[0, 1]/c**3)
        result.update(U_PZC_SHE_V=[float(pzc), float(error)], capacitance_e_per_V=[float(c), float(np.sqrt(cov[0, 0]))])
        print(f'Fit <Q> = C (U* - U_PZC) over {len(rows)} runs: U_PZC = {pzc:.4f} +- {error:.4f} V vs SHE, '
              f'C = {c:.3f} e/V = {c*uc:.1f} microF/cm2', flush=True)
    with open(Path(OUTPUT_ROOT)/'summary.json', 'w') as stream:
        json.dump(result, stream, indent=1)


def main():
    root = Path(OUTPUT_ROOT)
    root.mkdir(exist_ok=True)
    if (root/'plan.json').exists():                  # a restart keeps the potentials of the first start
        plan = json.loads((root/'plan.json').read_text())
    else:
        q0 = json.loads(Path(Q0_JSON).read_text())
        u_pzc, delta = q0['U_SHE_V'][0], q0['drop_V'][0]
        plan = [(float(u), md.SHE_ABSOLUTE_V+float(u)-delta, str(root/f'U_{u:+.3f}'/'nvtphi'))
                for u in np.linspace(U_EXP, u_pzc, N_RUNS)]
        (root/'plan.json').write_text(json.dumps(plan, indent=1))
        print(f'<U>_0 = {u_pzc:.4f} V vs SHE, <Delta phi_vac-cc>_0 = {delta:.4f} V', flush=True)
    for k, (u_star, voltage, output) in enumerate(plan):
        print(f'run {k}: U* = {u_star:+.4f} V vs SHE, V* = {voltage:.4f} V -> {output}.csv', flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(plan)), mp_context=mp.get_context('spawn')) as pool:
        jobs = {pool.submit(run_one, k, *job): k for k, job in enumerate(plan)}
        for job in as_completed(jobs):
            try:
                job.result()
                print(f'run {jobs[job]}: complete', flush=True)
            except Exception as error:
                failures.append(jobs[job])
                print(f'run {jobs[job]}: failed: {error}', flush=True)
    summary(plan, md.area(read(START_FILE)))
    if failures:
        raise SystemExit(f'Failed runs: {failures}; see their run.log')


if __name__ == '__main__':
    main()
