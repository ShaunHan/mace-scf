#!/usr/bin/env python3
import csv
import hashlib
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
from ase.constraints import FixAtoms, FixConstraint, Hookean
from ase.io import read
from ase.io.trajectory import Trajectory
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

# ------------------------------ user settings ------------------------------ #
ATOMS_FILE = 'IrO2OH_110_oer_init_0_49.xyz'
MODEL_FILE = 'fit_0_best_wf_final.model'
OUTPUT_ROOT = 'nvtphi_umbrella'
RUN_INDEXES = list(range(0, 10))                # Frames of ATOMS_FILE to run.
OXYGEN_PAIRS = {}                               # Optional {index: (O_id, O_id)}, zero-based; else the frame's
                                                # oxygen_pair, else chosen from the frame.
MAX_WORKERS, REPLICAS = len(RUN_INDEXES), 1     # Workers share one visible GPU.
DEVICE, ENABLE_CUEQ = 'cuda:0', True
TARGET_U_SHE = 1.60                             # V vs SHE; sets V* = 4.44 + U* - <Delta>.
# The dipole correction plane and the counter charge sheet, as fractions along the slab's non-periodic axis
# (None takes them from each frame, else places them as in the reference data: the dipole plane in the middle of the
# largest vacuum gap, the sheet 6 A above the outermost electrode atom, Ir and the O bound to it), and the Gaussian
# sigma of the sheet in A.
DIPOLE_CORRECTION_FRACTION, COUNTER_CHARGE_FRACTION, COUNTER_CHARGE_WIDTH = None, None, 1.0
CAPACITANCE, TAUPHI_FS = 0.05, 100.0            # C0 (e/V, whole cell) and tau set only the charge relaxation.
FIXED_DEPTH, WALL_GAP, WALL_K = 6.5, 3.0, 10.0  # A, A, eV/A^2.
O2_BOND, PAIR_CUTOFF = 1.60, 3.50               # A: an existing O2; adsorbate O to free O.
R_MIN, R_MAX, WINDOW_SPACING = 1.20, 3.50, 0.10  # A: one grid of umbrella centers.
UMBRELLA_K = 20.0                               # eV/A^2: thermal width 0.036 A at 300 K.
RELAX_STEPS, ALIGN_STEPS = 4000, 40000          # 2 ps at Q = 0, then 20 ps at constant potential averaging <Delta>.
# <Delta> in V. None: each run measures its own over ALIGN_STEPS, then holds V* fixed. A number skips the alignment
# and gives every run the same V*.
SHE_OFFSET = None
EQUIL_STEPS, SAMPLE_STEPS = 2000, 8000          # 1 ps + 4 ps per window: 144 to 151 ps per run.
TEMPERATURE_K, TIMESTEP_FS, FRICTION_PER_FS = 300.0, 0.5, 0.01
LOGINTERVAL, TRAJECTORY_INTERVAL, SEED = 20, 400, 7777   # 10 fs records, 0.2 ps frames (the restart points).
MAX_CHARGE_E, MAX_TEMPERATURE_K, MAX_FORCE_EV_A = 1.5, 1000.0, 100.0   # Stops for an instability only.
# -------------------------------------------------------------------------- #
PHYSICAL = ('TARGET_U_SHE DIPOLE_CORRECTION_FRACTION COUNTER_CHARGE_FRACTION COUNTER_CHARGE_WIDTH CAPACITANCE '
            'TAUPHI_FS FIXED_DEPTH WALL_GAP WALL_K O2_BOND PAIR_CUTOFF R_MIN R_MAX WINDOW_SPACING UMBRELLA_K '
            'RELAX_STEPS ALIGN_STEPS SHE_OFFSET EQUIL_STEPS SAMPLE_STEPS TEMPERATURE_K TIMESTEP_FS '
            'FRICTION_PER_FS LOGINTERVAL SEED').split()


def plain(value):
    return np.asarray(value).tolist()


def sha256(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=1, default=plain, allow_nan=False))
    os.replace(temporary, path)


def plane(source, name, value):
    """A plane of the slab as a fraction along its non-periodic axis: the setting, else the frame's name or the
    collector's key of that axis, else the placement of the reference data."""
    axis = int(np.flatnonzero(~source.pbc)[0])
    for candidate in (value, source.info.get(name), source.info.get(name.replace('_fraction', f"_{'xyz'[axis]}frac"))):
        if candidate is not None:
            return float(candidate)
    f = source.get_scaled_positions()[:, axis]
    s = np.sort(f)
    gaps = np.diff(np.append(s, s[0]+1.))
    cut = (s[np.argmax(gaps)]+.5*gaps.max()) % 1.         # the middle of the largest vacuum gap
    if name == 'dipole_correction_fraction':
        return float(cut)
    f = (f-cut) % 1.                                       # continuous across the vacuum
    metal = ~np.isin(source.numbers, [1, 8])
    electrode = metal | ((source.numbers == 8) & (source.get_all_distances(mic=True)[:, metal] < 2.3).any(axis=1))
    side = 1. if f[~electrode].mean() > f[electrode].mean() else -1.   # the water side
    edge = f[electrode].max() if side > 0 else f[electrode].min()
    return float((cut+edge+side*6./open_axis(source)[2]) % 1.)   # 6 A above the outermost electrode atom


def open_axis(atoms):
    """The non-periodic axis of the slab, the unit normal of its periodic plane and the cell height along it."""
    axis = int(np.flatnonzero(~atoms.pbc)[0])
    normal = np.cross(*np.delete(atoms.cell.array, axis, axis=0))
    normal = normal*np.sign(atoms.cell[axis]@normal)/np.linalg.norm(normal)
    return axis, normal, float(atoms.cell[axis]@normal)


def continuous(source):
    """The slab continuous across its largest vacuum gap along its non-periodic axis."""
    atoms = source.copy()
    axis = open_axis(atoms)[0]
    atoms.calc = None
    atoms.set_constraint()
    f = atoms.get_scaled_positions(wrap=False)[:, axis]
    s = np.sort(f % 1.)
    gaps = np.diff(np.append(s, s[0]+1.))
    cut = s[np.argmax(gaps)]+.5*gaps.max()
    g = (f-cut) % 1.+cut
    atoms.positions += (g+np.rint(np.mean(f-g))-f)[:, None]*atoms.cell[axis]
    return atoms


def environment(atoms, oxygen):
    di = atoms.get_distances(oxygen, np.flatnonzero(atoms.numbers == 77), mic=True)
    dh = atoms.get_distances(oxygen, np.flatnonzero(atoms.numbers == 1), mic=True)
    return dict(H_neighbors=int((dh < 1.25).sum()), Ir_neighbors=int((di < 2.6).sum()), nearest_Ir_A=float(di.min()))


def select_pair(atoms, index, mobile, height):
    """The chosen pair, else an existing O2, else the exposed adsorbate O with the nearest free O within PAIR_CUTOFF."""
    chosen = OXYGEN_PAIRS.get(index, atoms.info.get('oxygen_pair'))
    if chosen is not None:
        pair = sorted(int(i) for i in np.ravel(chosen))
        if len(set(pair)) != 2 or not set(pair) <= set(mobile):
            raise ValueError(f'{index}: the chosen pair must name two different mobile O')
        return pair, 'chosen'
    d = atoms.get_all_distances(mic=True)
    bonded = [(a, b) for k, a in enumerate(mobile) for b in mobile[k+1:] if d[a, b] < O2_BOND]
    if len(bonded) > 1:
        raise ValueError(f'{index}: several O-O bonds {bonded}; choose one in OXYGEN_PAIRS')
    if bonded:
        return sorted(bonded[0]), 'O2'
    top = height[atoms.numbers == 77].max()
    env = {o: environment(atoms, o) for o in mobile}
    adsorbed = [o for o in mobile if env[o]['Ir_neighbors'] == 1 and env[o]['H_neighbors'] <= 1
                and height[o] > top+.3]
    free = [o for o in mobile if env[o]['Ir_neighbors'] == 0]
    pairs = [(d[a, b], a, b) for a in adsorbed for b in free if d[a, b] <= PAIR_CUTOFF]
    if not pairs:
        raise ValueError(f'{index}: no exposed adsorbate O has a free O within PAIR_CUTOFF; set OXYGEN_PAIRS')
    return sorted(int(o) for o in min(pairs)[1:]), 'adsorbate + free O'


def prepare(source, index):
    """Atoms at Q = 0 with the dipole correction plane and the sheet; fixed atoms, wall height and O-O pair."""
    atoms = continuous(source)
    _, normal, length = open_axis(atoms)
    z = atoms.positions@normal
    if length-np.ptp(z) < 12.:
        raise ValueError(f'{index}: only {length-np.ptp(z):.1f} A of vacuum')
    fixed = [int(i) for i in np.flatnonzero(z < z.min()+FIXED_DEPTH)]
    mobile = [int(o) for o in np.flatnonzero(atoms.numbers == 8) if o not in set(fixed)]
    pair, kind = select_pair(atoms, index, mobile, z)
    cut = plane(source, 'dipole_correction_fraction', DIPOLE_CORRECTION_FRACTION)
    sheet = plane(source, 'counter_charge_fraction', COUNTER_CHARGE_FRACTION)
    atoms.info = dict(total_charge=0., counter_charge=0., counter_charge_width=COUNTER_CHARGE_WIDTH,
                      dipole_correction_fraction=cut, counter_charge_fraction=sheet)
    return atoms, fixed, mobile, float(z[mobile].max()+WALL_GAP), pair, kind


class DistanceUmbrella(FixConstraint):
    """Bias k/2 (d - center)^2 on the minimum-image distance d of two atoms."""
    def __init__(self, pair, center, stiffness):
        self.pair, self.center, self.k = list(pair), float(center), float(stiffness)

    def evaluate(self, atoms):
        vector = atoms.get_distance(*self.pair, mic=True, vector=True)
        distance = float(np.linalg.norm(vector))
        forces = np.zeros((len(atoms), 3))
        forces[self.pair[1]] = -self.k*(distance-self.center)*vector/distance
        forces[self.pair[0]] = -forces[self.pair[1]]
        return forces, .5*self.k*(distance-self.center)**2, distance

    def adjust_forces(self, atoms, forces):
        forces += self.evaluate(atoms)[0]

    def adjust_potential_energy(self, atoms):
        return self.evaluate(atoms)[1]

    def adjust_momenta(self, atoms, momenta):
        pass

    def get_removed_dof(self, atoms):
        return 0


def make_stages(distance):
    """Relax and align at the starting distance, move to the nearer end of the grid, then sample every window to the
    far end: formation (O-O coupling) from a separated pair, cleavage from a bonded one."""
    grid = np.round(np.arange(R_MIN, R_MAX+1e-9, WINDOW_SPACING), 6)
    if not R_MIN <= distance <= R_MAX:
        raise ValueError(f'Starting O-O distance {distance:.2f} A lies outside R_MIN..R_MAX')
    start = int(np.argmin(np.abs(grid-distance)))
    direction, approach, centers = (('cleavage', grid[start-1::-1] if start else grid[:0], grid)
                                    if distance < .5*(R_MIN+R_MAX) else ('formation', grid[start+1:], grid[::-1]))
    stages = [dict(stage='relax', window=-1, center_A=float(distance), steps=RELAX_STEPS)]
    if SHE_OFFSET is None:
        stages.append(dict(stage='align', window=-1, center_A=float(distance), steps=ALIGN_STEPS))
    stages += [dict(stage='approach', window=-1, center_A=float(center), steps=EQUIL_STEPS) for center in approach]
    for window, center in enumerate(centers):
        stages += [dict(stage=f'{direction} {phase}', window=window, center_A=float(center), steps=steps)
                   for phase, steps in (('equil', EQUIL_STEPS), ('sample', SAMPLE_STEPS))]
    if TRAJECTORY_INTERVAL % LOGINTERVAL or any(stage['steps'] % TRAJECTORY_INTERVAL for stage in stages):
        raise ValueError('Stage lengths must be multiples of TRAJECTORY_INTERVAL, and that of LOGINTERVAL')
    return stages


def make_calculator(model_file):
    import torch
    from mace_scf.calculators.potential_response import MACEPotentialResponse
    torch.set_num_threads(1)
    return MACEPotentialResponse(model_path=model_file, device=DEVICE, default_dtype='float64', constant_potential=True,
                                 enable_cueq=ENABLE_CUEQ)


def charge_check(atoms, dq=2.e-3):
    """At Q = 0, dE/dQ by central difference must equal the cell voltage, and dV/dQ must be positive."""
    values = []
    for q in (-dq, 0., dq):
        atoms.info.update(total_charge=q, counter_charge=-q)
        atoms.calc.reset()
        energy = atoms.get_potential_energy(apply_constraint=False)
        values.append((energy, atoms.calc.results['cell_voltage'], atoms.calc.results['work_function']))
    atoms.info.update(total_charge=0., counter_charge=0.)
    atoms.calc.reset()
    (em, vm, wm), (_, v, w), (ep, vp, wp) = values
    result = dict(cell_voltage_V=v, dE_dQ_fd_V=(ep-em)/(2*dq), work_function_eV=w, delta_V=w-v,
                  dV_dQ_V_per_e=(vp-vm)/(2*dq), dWF_dQ_V_per_e=(wp-wm)/(2*dq))
    if abs(result['dE_dQ_fd_V']-v) > 5.e-3 or result['dV_dQ_V_per_e'] <= 0.:
        raise RuntimeError(f'Charge response fails: {result}')
    return result


def simulate(source, index, replica, model_file, model_sha, directory):
    from mace_scf.md import NVTPhiLangevin
    atoms, fixed, mobile, wall, pair, kind = prepare(source, index)
    stages = make_stages(atoms.get_distance(*pair, mic=True))
    # What a resumed run must share with its start: the physics, not the text of this file.
    identity = dict(settings={k: globals()[k] for k in PHYSICAL}, model_sha256=model_sha, replica=replica,
                    pair=pair, fixed=fixed, wall_A=wall, stages=stages,
                    initial=dict(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell.array,
                                 info=atoms.info))

    def canonical(value):
        return json.dumps(value, sort_keys=True, default=plain)
    run_id = hashlib.sha256(canonical(identity).encode()).hexdigest()
    config, traj_path, csv_path = (directory/name for name in ('run.json', 'md.traj', 'md.csv'))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index, replica]))
    state = None
    if config.exists():
        stored = json.loads(config.read_text())
        changed = [key for key in identity if canonical(stored.get(key)) != canonical(identity[key])]
        if changed:
            raise ValueError(f'{", ".join(changed)} differ from this run; use a fresh output folder')
        print(f'Resuming with driver {sha256(__file__)[:12]}, started with {stored.get("driver_sha256", "?")[:12]}',
              flush=True)
        if traj_path.exists():
            with Trajectory(traj_path) as previous:
                if len(previous):
                    atoms = previous[-1]
                    state = atoms.info.pop('restart')
    elif traj_path.exists() or csv_path.exists():
        raise ValueError('Output exists without run.json; refusing to overwrite')
    else:
        write_json(config, dict(identity, run_id=run_id, driver_sha256=sha256(__file__), pair_kind=kind,
                                model_file=str(model_file)))
    stage_id, done = (0, 0) if state is None else (state['stage'], state['done'])
    if state is not None:
        rng.bit_generator.state = state['rng']
        if done >= stages[stage_id]['steps']:
            stage_id, done = stage_id+1, 0
        if csv_path.exists():
            # The trajectory is the record of the run; drop CSV rows written after its last frame.
            with csv_path.open(newline='') as stream:
                reader = csv.DictReader(stream)
                fields, kept = reader.fieldnames, [row for row in reader if int(row['step']) <= state['step']]
            with csv_path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(kept)
    bias = DistanceUmbrella(pair, stages[min(stage_id, len(stages)-1)]['center_A'], UMBRELLA_K)
    walls = [Hookean(a1=o, a2=(*open_axis(atoms)[1], -wall), k=WALL_K) for o in mobile]
    atoms.set_constraint([bias, FixAtoms(indices=fixed)]+walls)
    atoms.calc = make_calculator(model_file)
    if state is None:
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE_K, force_temp=True, rng=rng)
        write_json(directory/'charge_response.json', charge_check(atoms))
    with ExitStack() as stack:
        dyn = stack.enter_context(NVTPhiLangevin(
            atoms, timestep=TIMESTEP_FS*units.fs, temperature_K=TEMPERATURE_K, friction=FRICTION_PER_FS/units.fs,
            target_potential=TARGET_U_SHE, she_offset=SHE_OFFSET, alignment_time=ALIGN_STEPS*TIMESTEP_FS*units.fs,
            C0=CAPACITANCE, tauphi=TAUPHI_FS*units.fs, fixcm=False, rng=rng, logfile=str(directory/'md.log'),
            loginterval=LOGINTERVAL))
        if state is not None:
            dyn.nsteps = state['step']
            dyn.restore_potentiostat_state(state['potentiostat'])
        trajectory = stack.enter_context(Trajectory(traj_path, 'a'))
        stream = stack.enter_context(csv_path.open('a', newline='', buffering=1))
        writer, last = None, -1 if state is None else state['step']
        start = dyn.nsteps-done

        def record():
            nonlocal writer, last
            if dyn.nsteps <= last:
                return  # ASE also observes step 0 of a fresh run.
            last = dyn.nsteps
            stage, r = stages[stage_id], atoms.calc.results
            energy = float(atoms.get_potential_energy(apply_constraint=False))
            forces, temperature, charge = atoms.get_forces(md=True), float(atoms.get_temperature()), dyn.electrode_charge
            if (not np.isfinite(forces).all() or temperature > MAX_TEMPERATURE_K or abs(charge) > MAX_CHARGE_E
                    or np.linalg.norm(forces, axis=1).max() > MAX_FORCE_EV_A):
                raise RuntimeError(f'Stopped at step {dyn.nsteps}: T = {temperature:.0f} K, Q = {charge:+.3f} e or '
                                   'a force is out of range; inspect the last records')
            _, umbrella, distance = bias.evaluate(atoms)
            row = dict(step=dyn.nsteps, time_fs=dyn.nsteps*TIMESTEP_FS, stage=stage['stage'], window=stage['window'],
                       center_A=bias.center, distance_A=distance, bias_eV=umbrella, energy_model_eV=energy,
                       temperature_K=temperature, charge_e=charge, cell_voltage_V=float(r['cell_voltage']),
                       target_cell_voltage_V=dyn.target_cell_voltage, wf_eV=float(r['work_function']),
                       U_SHE_V=float(r['electrode_potential_she']), delta_V=float(r['she_offset']),
                       mean_delta_V=dyn.mean_offset, aligned=int(dyn.aligned))
            for j, oxygen in enumerate(pair, 1):
                row.update({f'O{j}_{key}': value for key, value in environment(atoms, oxygen).items()})
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if stream.tell() == 0:
                    writer.writeheader()
            writer.writerow(row)
            if dyn.nsteps % TRAJECTORY_INTERVAL:
                return
            frame = atoms.copy()
            frame.set_constraint([])
            frame.info['restart'] = dict(step=dyn.nsteps, stage=stage_id, done=dyn.nsteps-start,
                                         rng=rng.bit_generator.state, potentiostat=dyn.potentiostat_state())
            trajectory.write(frame, energy=energy, forces=forces)

        if state is None:
            record()
        dyn.attach(record, interval=LOGINTERVAL)
        while stage_id < len(stages):
            stage = stages[stage_id]
            bias.center, dyn.frozen = stage['center_A'], stage['stage'] == 'relax'
            start = dyn.nsteps-done
            print(f'{index}/{replica} {stage["stage"]} w{stage["window"]}: center {bias.center:.2f} A, '
                  f'{stage["steps"]-done} steps', flush=True)
            dyn.run(stage['steps']-done)
            stage_id, done = stage_id+1, 0
    print(f'Complete at step {dyn.nsteps}: held V* = {dyn.target_cell_voltage:.3f} V and sampled <U> = '
          f'{dyn.sampled_potential:+.3f} V vs SHE with <Delta> = {dyn.sampled_offset:.3f} V', flush=True)


def run_one(source, index, replica, model_file, model_sha, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory/'running.lock'
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))  # One process per output folder.
    except FileExistsError:
        raise RuntimeError(f'{lock} exists: another run is active there, or one was killed; delete it to resume') from None
    try:
        with open(directory/'run.log', 'a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                simulate(source, index, replica, model_file, model_sha, directory)
            except Exception:
                traceback.print_exc()
                raise
    finally:
        lock.unlink(missing_ok=True)
    return index, replica


def main():
    frames = read(ATOMS_FILE, index=':')
    indexes = list(RUN_INDEXES)
    if not indexes or len(set(indexes)) != len(indexes) or not set(indexes) <= set(range(len(frames))):
        raise ValueError('RUN_INDEXES must list distinct frames of ATOMS_FILE')
    for index in indexes:
        atoms, _, _, wall, pair, kind = prepare(frames[index], index)
        stages = make_stages(atoms.get_distance(*pair, mic=True))
        print(f'{index}: {kind} pair {pair} at {atoms.get_distance(*pair, mic=True):.2f} A, {stages[-1]["stage"]} '
              f'over {stages[-1]["window"]+1} windows, {sum(s["steps"] for s in stages)*TIMESTEP_FS/1000:.1f} ps; '
              f'sheet at fraction {atoms.info["counter_charge_fraction"]:.3f}, wall {wall:.1f} A', flush=True)
    model = Path(MODEL_FILE).resolve(strict=True)
    model_sha, failures = sha256(model), []
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(indexes)*REPLICAS),
                             mp_context=mp.get_context('spawn')) as pool:
        jobs = {pool.submit(run_one, frames[i], i, rep, str(model), model_sha,
                            (Path(OUTPUT_ROOT)/f'umbrella_{i}'/f'replica_{rep}').resolve()): (i, rep)
                for i in indexes for rep in range(REPLICAS)}
        for job in as_completed(jobs):
            try:
                job.result()
                print(f'{jobs[job]}: complete', flush=True)
            except Exception as error:
                failures.append(jobs[job])
                print(f'{jobs[job]}: failed: {error}', flush=True)
    if failures:
        raise SystemExit(f'Failed runs: {failures}; see their run.log')


if __name__ == '__main__':
    main()
