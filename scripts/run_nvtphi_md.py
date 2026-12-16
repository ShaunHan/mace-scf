#!/usr/bin/env python3
"""Constant potential MD of Pt(111) in water with MACE-VOLT: N_RUNS runs on a ladder of cell voltages, in parallel.

Run k holds V* = 4.44 V + U* - DELTA_Q0 between the electrode and the counter charge sheet with NVTPhiLangevin
(Deissenbeck et al., PRL 126, 136803, Eq. 7), U* evenly spaced from U_MIN to U_MAX, and starts from frame k of
ATOMS_FILE (the start frames of run_nvt_md.py, modulo their number). The runs differ only in V*, the start frame and
the random seed.
V* is what a run holds, exactly. Its potential on the SHE scale is the one it samples, <U> = <WF>/e - 4.44 V. The drop
from the sheet to the vacuum, Delta phi_vac-cc = WF/e - dE/dQ, changes with the charge, so <U> = U* only at zero charge
and only if DELTA_Q0 is the <Delta phi_vac-cc>_0 of this model (run_nvt_md.py prints it). A DELTA_Q0 that is off shifts
the ladder and nothing else: every result below is read from sampled values.
A wall WALL_GAP above the water of the start frame keeps every molecule in the water. Every sample records ions, the
number of ions in the water (0 while all of it is water, whatever adsorbs), and every trajectory frame the share of
its charge the electrode holds, electrode_share.
Each run writes OUTPUT_ROOT/U_<U*>/md.csv and md.traj; a later start continues every run from its own md.traj. At the
end, per run: <Q>, <U>, <Delta phi_vac-cc> and the two slopes its fluctuations give exactly, d<Q>/dV* = var(Q)/kT and
d<U>/dV* = cov(U, Q)/kT. Then the samples of all runs together give the ensemble at any V exactly (multistate
reweighting), with errors from leaving out one run at a time, in OUTPUT_ROOT/summary.json:
    V_0 and U_PZC = <U> at V_0    where <Q> = 0: the potential of zero charge,
    C_cc = d<Q>/dV                the capacitance to the sheet,
    C = d<Q>/d<U>                 the capacitance on the SHE scale,
at V_0 and at every V* of the ladder. These are the values to compare with experiment: every patch of a real
electrode fluctuates in charge as this cell does. run_nvt_md.py holds Q = 0 exactly and stops that fluctuation, so its
<U>_0 is not U_PZC.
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
from scipy.optimize import brentq
from scipy.special import logsumexp

# ------------------------------ user settings ------------------------------ #
MODEL_FILE = 'fit_0_stage4_Pt.model'
ATOMS_FILE = 'PtOH_111_md_start.xyz'            # the start frames of run_nvt_md.py; run k starts from frame k
OUTPUT_ROOT = 'nvtphi_md'
U_MIN, U_MAX, N_RUNS = 0.28, 0.78, 20          # V vs SHE: the ladder U*; V* = 4.44 + U* - DELTA_Q0 (1.07 to 1.57 V)
DELTA_Q0 = 3.65                                 # V: <Delta phi_vac-cc>_0 of this model at zero charge
MAX_WORKERS = N_RUNS                            # Workers share one visible GPU.
DEVICE, DTYPE, ENABLE_CUEQ = 'cuda', 'float64', True
CAPACITANCE, TAUPHI_FS = 0.05, 100.0            # C0 (e/V, whole cell) and tau set only the charge relaxation.
TEMPERATURE_K, TIMESTEP_FS, FRICTION_PER_FS = 300.0, 0.5, 0.01
# 150 ps = 3e5 steps, 95 h for 20 runs on one H100 (3,200 steps/h each). The charge follows V* in 2 to 3 ps, the
# water in about 25 ps.
EQUILIBRATION_PS, PRODUCTION_PS = 25.0, 125.0
SAMPLE_INTERVAL, TRAJECTORY_INTERVAL, SEED = 20, 1000, 7777
WALL_GAP, WALL_K = 6.0, 10.0                    # A, eV/A^2: a wall above the water; no molecule leaves it.
# A run is unstable when the temperature or a force passes these, or an atom crosses the vacuum. Neither comes near
# in a thermal state at 300 K.
MAX_TEMPERATURE_K, MAX_FORCE_EV_A = 1000.0, 100.0
# An unstable run goes back REWIND_STEPS (1 ps) in its trajectory and continues from there with new random forces,
# at most REWINDS times; run.log names every rewind. 0 stops the run instead.
REWINDS, REWIND_STEPS = 3, 2000
# True: only the states of an atom within INSULATING_LEVEL_RANGE (eV) of its neutral level change their electrons:
# those of the electrode, the surface O and the ions. The states further away, the valence and conduction bands of
# the water, keep the electrons of the neutral atom at every voltage. False runs the model as trained.
INSULATING_ATOM_CHARGE_CONSTRAINT = True
# 1.5 eV: the middle of the ranges that keep the chemistry and remove the dielectric breakdown (1.3 to 1.7 eV at
# IrO2(110)). Every run of one study needs the same range.
INSULATING_LEVEL_RANGE = 1.5
SHE_ABSOLUTE_V = 4.44                           # absolute SHE potential (Trasatti, IUPAC)
# -------------------------------------------------------------------------- #
COLUMNS = ['step', 'time_ps', 'charge_e', 'temperature_K', 'energy_eV', 'work_function_eV', 'fermi_level_eV',
           'vacuum_potential_V', 'dE_dQ_V', 'drop_V', 'U_SHE_V', 'ions', 'electrode_share']


class Unstable(RuntimeError):
    pass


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
                              enable_cueq=ENABLE_CUEQ,
                              insulating_atom_charge_constraint=INSULATING_ATOM_CHARGE_CONSTRAINT,
                              insulating_level_range=INSULATING_LEVEL_RANGE)


def charge_check(atoms, step, dq=2.e-3):
    """While the liquid insulates, the charge stays on the electrode and the vacuum over the sheet follows it:
    dWF/dQ = dV/dQ (Gauss), by central difference at the current Q. Their ratio is the share of its charge the
    electrode holds, in md.csv at every trajectory frame; it falls when the liquid takes charge."""
    charge, values = float(atoms.info['total_charge']), []
    for q in (charge-dq, charge+dq, charge):               # the last evaluation leaves the calculator at the run's Q
        atoms.info.update(total_charge=q, counter_charge=-q)
        atoms.calc.reset()
        atoms.get_potential_energy(apply_constraint=False)
        values.append((float(atoms.calc.results['cell_voltage']), float(atoms.calc.results['work_function'])))
    (vm, wm), (vp, wp), _ = values
    share = (wp-wm)/(vp-vm)
    # No cell is stiffer than the empty capacitor between the sheet and the nearest atom of the electrode (not H or
    # O), dV/dQ = d/(eps0 A): one that is has no states for its charge. Tested when a run starts.
    f = atoms.get_scaled_positions(wrap=False)[~np.isin(atoms.numbers, [1, 8]), 2]
    gap = np.abs((f-atoms.info['counter_charge_fraction']+.5) % 1.-.5).min()
    empty = 180.9513*gap*atoms.cell.volume/np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))**2
    if step == 0 and not 0. < (vp-vm)/(2*dq) <= empty:
        raise RuntimeError(f'dV/dQ = {(vp-vm)/(2*dq):.1f} V/e at Q = {charge:+.3f} e is not between zero and that of '
                           f'the empty capacitor ({empty:.1f} V/e): the electrode has no states for its charge')
    return share


def rewind(directory):
    """Drops the last REWIND_STEPS of the trajectory of an unstable run, which then resumes there with new random
    forces. Returns the number of rewinds of the run, or None when REWINDS are used up."""
    path = directory/'md.traj'
    frames = read(path, index=':') if path.exists() and path.stat().st_size else []
    if not frames or frames[-1].info.get('rewinds', 0) >= REWINDS:
        return None
    count = frames[-1].info.get('rewinds', 0)+1
    kept = [f for f in frames if f.info['md_step'] <= frames[-1].info['md_step']-REWIND_STEPS] or frames[:1]
    kept[-1].info['rewinds'] = count
    with Trajectory(path.with_suffix('.tmp'), 'w') as trajectory:
        for frame in kept:
            trajectory.write(frame)
    os.replace(path.with_suffix('.tmp'), path)
    return count


def simulate(k, voltage, directory):
    import torch
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from mace_scf.md import NVTPhiLangevin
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
    rewinds = int(info.get('rewinds', 0)) if resume else 0
    atoms.info = {'counter_charge_width': float(info.get('counter_charge_width', 1.)),
                  'counter_charge_fraction': plane('counter_charge'),
                  'dipole_correction_fraction': plane('dipole_correction'),
                  'total_charge': charge, 'counter_charge': -charge, 'rewinds': rewinds}
    # A wall above the water: a molecule that evaporates would cross the vacuum to the back of the slab. Then FixCom:
    # the thermostat noise would move the cell against the wall, the sheet and the dipole plane.
    water = np.flatnonzero(np.isin(atoms.numbers, [1, 8]))
    wall = start.positions[water, 2].max()+WALL_GAP
    atoms.set_constraint([Hookean(a1=int(i), a2=(0., 0., 1., -wall), k=WALL_K) for i in water]+[FixCom()])
    # One generator for the segment: the seeds [SEED, k] and [SEED, k, 0] give the same numbers, and the first
    # thermostat step would then add the starting velocities once more.
    rng = np.random.default_rng([SEED, k, step, rewinds])
    if not atoms.get_momenta().any():
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE_K, rng=rng)
        Stationary(atoms)
    atoms.calc = calculator()
    dyn = NVTPhiLangevin(atoms, TIMESTEP_FS*units.fs, temperature_K=TEMPERATURE_K, friction=FRICTION_PER_FS/units.fs,
                         cell_voltage=voltage, C0=CAPACITANCE, tauphi=TAUPHI_FS*units.fs, fixcm=False, rng=rng)
    dyn.nsteps = step
    kept = [line for line in csv_path.read_text().splitlines()[1:] if int(line.split(',')[0]) <= step] if resume else []
    csv_path.write_text('\n'.join([','.join(COLUMNS)]+kept)+'\n')
    print(f'run {k}: frame {k % len(frames)} of {ATOMS_FILE}, V* = {voltage:.4f} V, wall at {wall:.2f} A, from MD step '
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
            last, r, q = n, atoms.calc.results, dyn.electrode_charge
            largest, temperature = np.linalg.norm(r['forces'], axis=1).max(), atoms.get_temperature()
            if not largest <= MAX_FORCE_EV_A:
                raise Unstable(f'step {n}: a force of {largest:.0f} eV/A, above {MAX_FORCE_EV_A:.0f}')
            if temperature > MAX_TEMPERATURE_K:
                raise Unstable(f'step {n}: T = {temperature:.0f} K, above {MAX_TEMPERATURE_K:.0f}')
            phi, v = float(r['work_function']), float(r['cell_voltage'])
            row = [n, n*TIMESTEP_FS/1000., q, temperature, float(r['energy']), phi,
                   float(r['fermi_level']), float(r['vacuum_potential']), v, phi-v, phi-SHE_ABSOLUTE_V, ions(atoms)]
            share = float('nan')
            if n % TRAJECTORY_INTERVAL == 0:
                share = charge_check(atoms, n)
                atoms.info.update(md_step=n, electrode_share=share)
                held = atoms.constraints
                atoms.constraints = []          # frames without the wall and FixCom
                trajectory.write(atoms)
                atoms.constraints = held
                torch.cuda.empty_cache()
            stream.write(','.join(f'{x:.10g}' for x in row+[share])+'\n')

        dyn.attach(record, interval=SAMPLE_INTERVAL)
        record()
        try:
            dyn.run(max(round((EQUILIBRATION_PS+PRODUCTION_PS)*1000/TIMESTEP_FS)-step, 0))
        except ValueError as error:
            if 'within half a cell' not in str(error):
                raise
            raise Unstable(f'step {dyn.nsteps}: an atom crossed the vacuum') from error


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
            while True:
                try:
                    simulate(k, voltage, directory)
                    break
                except Unstable as error:
                    count = rewind(directory)
                    if count is None:
                        traceback.print_exc()
                        raise
                    print(f'Unstable at {error}; rewind {count} of {REWINDS}', flush=True)
                except Exception:
                    traceback.print_exc()
                    raise
    finally:
        lock.unlink(missing_ok=True)
    return k


def reweighted(samples, voltages, kT):
    """Multistate reweighting (MBAR; Shirts and Chodera, J. Chem. Phys. 129, 124105 (2008)) of the samples (Q, U, V*)
    of all runs. A run at V* samples exp(-(E - V* Q)/kT), so every sample, weighted by 1/sum_k N_k exp(f_k + V*_k Q/kT),
    stands for exp(-E/kT), and exp(V Q/kT) turns the samples into the ensemble at any V. Returns one row per voltage:
    <Q>, <U>, C_cc = d<Q>/dV = var(Q)/kT and C = d<Q>/d<U> = var(Q)/cov(U, Q); first a row for V_0, where <Q> = 0,
    that holds V_0 in place of <Q> (NaN when <Q> does not change sign over the voltages)."""
    q, u = (np.concatenate([s[i] for s in samples]) for i in (0, 1))
    v = np.array([[s[2]] for s in samples])/kT
    log_n = np.log([[len(s[0])] for s in samples])
    order = np.argsort(v[:, 0])                           # start: thermodynamic integration, -df/dv = <Q>
    mean_q = np.array([s[0].mean() for s in samples])[order]
    f = np.zeros_like(v)
    f[order, 0] = -np.concatenate([[0.], np.cumsum(np.diff(v[order, 0])*(mean_q[1:]+mean_q[:-1])/2)])
    f -= f[0]
    for _ in range(100):                                  # Newton steps on the convex MBAR objective, f_0 = 0
        log_p = log_n+f+v*q
        p = np.exp(log_p-logsumexp(log_p, axis=0))
        step = np.linalg.solve((np.diag(p.sum(1))-p@p.T)[1:, 1:], (p.sum(1)-np.exp(log_n[:, 0]))[1:])
        f[1:, 0] -= step
        if np.abs(step).max() < 1e-10:
            break
    log_w = -logsumexp(log_n+f+v*q, axis=0)

    def at(voltage):
        w = np.exp(voltage*q/kT+log_w-logsumexp(voltage*q/kT+log_w))
        mq, mu = w@q, w@u
        return np.array([mq, mu, w@(q-mq)**2/kT, w@(q-mq)**2/(w@((q-mq)*(u-mu)))])
    low, high = min(voltages), max(voltages)              # <Q> rises with V: d<Q>/dV = var(Q)/kT
    zero = brentq(lambda x: at(x)[0], low, high, xtol=1e-7) if at(low)[0] < 0. < at(high)[0] else np.nan
    return np.array([[zero, *at(zero)[1:]]]+[at(x) for x in voltages])


def summary(root, runs):
    atoms = read(ATOMS_FILE, index=0)
    kT, uc = units.kB*TEMPERATURE_K, 1602.176634/np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))
    rows, samples = [], []
    for run in runs:
        path = root/run['folder']/'md.csv'
        if not path.exists():
            continue
        d = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True, invalid_raise=False))
        d = d[d['time_ps'] > EQUILIBRATION_PS]
        if len(d) < 20:
            continue
        q, u, drop = (jackknife(d[name]) for name in ('charge_e', 'U_SHE_V', 'drop_V'))
        share = d['electrode_share'][np.isfinite(d['electrode_share'])]
        rows.append(dict(run, samples=len(d), charge_e=q, U_SHE_V=u, drop_V=drop,
                         capacitance_e_per_V=float(d['charge_e'].var()/kT),
                         dU_dV=float(np.cov(d['U_SHE_V'], d['charge_e'])[0, 1]/kT),
                         dE_dQ_minus_target_V=float(d['dE_dQ_V'].mean()-run['V_target_V']),
                         electrode_share=[float(share.mean()), float(share.min())] if len(share) else None,
                         samples_with_ions=float((d['ions'] > 0).mean())))
        samples.append((d['charge_e'], d['U_SHE_V'], run['V_target_V']))
        print(f'V* = {run["V_target_V"]:.4f} V (U* = {run["U_target_V"]:+.4f} V), {len(d)} samples: <Q> = '
              f'{q[0]:+.4f} +- {q[1]:.4f} e ({q[0]*uc:+.2f} microC/cm2), <U> = {u[0]:+.4f} +- {u[1]:.4f} V vs SHE, '
              f'<Delta phi_vac-cc> = {drop[0]:.4f} V, <dE/dQ> - V* = {rows[-1]["dE_dQ_minus_target_V"]:+.4f} V, '
              f'var(Q)/kT = {rows[-1]["capacitance_e_per_V"]:.3f} e/V = {rows[-1]["capacitance_e_per_V"]*uc:.1f} '
              f'microF/cm2, cov(U, Q)/kT = {rows[-1]["dU_dV"]:+.3f}, ions in {rows[-1]["samples_with_ions"]:.2%} of '
              'the samples'
              + (f', electrode share {share.mean():.2f} (min {share.min():.2f})' if len(share) else ''), flush=True)
    result = dict(DELTA_Q0_V=DELTA_Q0, runs=rows)
    if len(rows) >= 4:
        voltages, scale = np.array([s[2] for s in samples]), [1., 1., uc, uc]
        full = reweighted(samples, voltages, kT)*scale
        jack = np.array([reweighted(samples[:i]+samples[i+1:], voltages, kT)*scale for i in range(len(samples))])
        error = np.sqrt((len(jack)-1)/len(jack)*((jack-jack.mean(0))**2).sum(0))
        (v0, pzc, c_cc, c), (v0_error, pzc_error, c_cc_error, c_error) = full[0], error[0]
        result.update(zero_charge_voltage_V=[v0, v0_error], U_PZC_SHE_V=[pzc, pzc_error],
                      capacitance_to_sheet_microF_per_cm2=[c_cc, c_cc_error], capacitance_microF_per_cm2=[c, c_error],
                      reweighted=[dict(V_target_V=x, charge_e=[a[0], b[0]], U_SHE_V=[a[1], b[1]],
                                       capacitance_to_sheet_microF_per_cm2=[a[2], b[2]],
                                       capacitance_microF_per_cm2=[a[3], b[3]])
                                  for x, a, b in zip(voltages, full[1:], error[1:])])
        print(f'All {len(rows)} runs together (multistate reweighting; errors from leaving out one run at a time):\n'
              f'  <Q> = 0 at V_0 = {v0:.4f} +- {v0_error:.4f} V: U_PZC = <U> = {pzc:.4f} +- {pzc_error:.4f} V vs SHE, '
              f'C_cc = {c_cc:.1f} +- {c_cc_error:.1f} and C = {c:.1f} +- {c_error:.1f} microF/cm2, '
              f'<Delta phi_vac-cc> = {pzc+SHE_ABSOLUTE_V-v0:.4f} V (the DELTA_Q0 of this model)\n'
              f'  {"V":>8s} {"<Q> (e)":>17s} {"<U> (V vs SHE)":>17s} {"C_cc (microF/cm2)":>18s} '
              f'{"C (microF/cm2)":>15s}', flush=True)
        for x, a, b in zip(voltages, full[1:], error[1:]):
            print(f'  {x:8.4f} {a[0]:+8.4f} +- {b[0]:.4f} {a[1]:+8.4f} +- {b[1]:.4f} {a[2]:11.1f} +- {b[2]:4.1f} '
                  f'{a[3]:8.1f} +- {b[3]:4.1f}', flush=True)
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
