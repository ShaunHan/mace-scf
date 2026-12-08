#!/usr/bin/env python3
"""Free energy profiles of the runs of run_nvtphi_umbrella.py: one line and one profile per run, then per state.

For every OUTPUT_ROOT/umbrella_<frame>/replica_<n>: the profile F(r) = -kT ln P(r) along the O-O distance from the
weighted histogram analysis (WHAM) of its sampling stages, written to profile.csv in its folder, and
    barrier, dG   the top between the reactant minimum (r >= REACTANT_MIN) and the product minimum (r <= PRODUCT_MAX),
                  and the product minus the reactant, with the standard deviation over BOOTSTRAPS resamplings of
                  BLOCK_PS blocks inside every window;
    b1, b2        the barrier from the first and from the second half of every window (equal when the windows are
                  equilibrated);
    overlap       the smallest shared area of the histograms of neighbouring windows; at 0 the profile has a gap
                  there and its two sides are not connected: discard the run or add the missing window;
    U, Q, H+      what the run sampled over its reactant windows (centers >= REACTANT_MIN) and in the window at the
                  top: <U> vs SHE, <Q> and the protons in the water (its H3O+ minus its OH-);
    share         the smallest share of its charge the electrode held.
A run holds one cell voltage. Its potential is the <U> of its reactant windows; a proton released on the way sits
near the sheet and lowers the <U> of the later windows. The runs of one state (the state of their start frame in
ATOMS_FILE) are averaged at the end, with their scatter. All of it goes to OUTPUT_ROOT/umbrella_summary.json.
"""
import csv
import json
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read

# ------------------------------ user settings ------------------------------ #
OUTPUT_ROOT = 'nvtphi_umbrella'                    # that of run_nvtphi_umbrella.py
ATOMS_FILE = 'IrO2OH_110_OER_mdstart_0_49.xyz'  # for the state of every start frame; None skips the states
REACTANT_MIN, PRODUCT_MAX = 2.30, 1.75          # A
BIN_WIDTH = 0.01                                # A
BLOCK_PS, BOOTSTRAPS, SEED = 0.2, 100, 7777
# -------------------------------------------------------------------------- #
TABLE = (('barrier', 'barrier_eV', '7.2f'), ('+-', 'barrier_error_eV', '5.2f'), ('dG', 'dG_eV', '+6.2f'),
         ('+-', 'dG_error_eV', '5.2f'), ('top A', 'r_top_A', '5.2f'), ('b1', 'barrier_first_half_eV', '5.2f'),
         ('b2', 'barrier_second_half_eV', '5.2f'), ('overlap', 'smallest_overlap', '7.3f'),
         ('U reac', 'U_reactant_SHE_V', '+6.2f'), ('U top', 'U_top_SHE_V', '+6.2f'),
         ('Q reac', 'Q_reactant_e', '+6.2f'), ('Q top', 'Q_top_e', '+6.2f'),
         ('H+ reac', 'water_protons_reactant', '+7.2f'),
         ('H+ top', 'water_protons_top', '+6.2f'), ('share', 'smallest_electrode_share', '5.2f'))


def wham(centers, samples, k, kT, edges):
    """F on the bins from windows with the bias k/2 (r - center)^2: the WHAM equations iterated to convergence."""
    r = .5*(edges[1:]+edges[:-1])
    counts = np.array([np.histogram(x, edges)[0] for x in samples], dtype=float)
    bias = np.exp(-.5*k*(r[None, :]-np.asarray(centers)[:, None])**2/kT)
    total, n, f = counts.sum(axis=0), counts.sum(axis=1), np.ones(len(centers))
    for _ in range(100000):
        p = total/((n*f)@bias)
        new = 1./(bias@p)
        done = np.abs(np.log(new/f)).max() < 1e-9
        f = new
        if done:
            break
    with np.errstate(divide='ignore'):
        return r, -kT*np.log(p/p.sum())


def points(r, f):
    """The reactant minimum, the product minimum and the top between them (bins with samples); the barrier, dG."""
    r, f = r[np.isfinite(f)], f[np.isfinite(f)]
    reactant, product = np.flatnonzero(r >= REACTANT_MIN), np.flatnonzero(r <= PRODUCT_MAX)
    a, b = reactant[np.argmin(f[reactant])], product[np.argmin(f[product])]
    top = b+np.argmax(f[b:a+1])
    return dict(r_reactant_A=float(r[a]), r_top_A=float(r[top]), r_product_A=float(r[b]),
                barrier_eV=float(f[top]-f[a]), dG_eV=float(f[b]-f[a]))


def analyze(folder, rng):
    settings = json.loads((folder/'run.json').read_text())['settings']
    k, kT = settings['UMBRELLA_K'], units.kB*settings['TEMPERATURE_K']
    with (folder/'md.csv').open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['stage'].endswith('sample')]
    window = np.array([int(row['window']) for row in rows])
    windows = sorted(set(window.tolist()))
    if len(windows) < 3:
        return None
    column = {name: np.array([float(row[name]) for row in rows]) for name in ('center_A', 'distance_A', 'charge_e',
                                                                              'U_SHE_V')}
    centers = np.array([column['center_A'][window == w][0] for w in windows])
    samples = [column['distance_A'][window == w] for w in windows]
    low, high = min(x.min() for x in samples), max(x.max() for x in samples)
    edges = np.arange(np.floor(low/BIN_WIDTH), np.ceil(high/BIN_WIDTH)+1)*BIN_WIDTH
    r, f = wham(centers, samples, k, kT, edges)
    if centers.max() < REACTANT_MIN or centers.min() > PRODUCT_MAX:
        return None
    result = dict(windows=len(windows), target_cell_voltage_V=float(rows[-1]['target_cell_voltage_V']), **points(r, f))
    # Errors: blocks of BLOCK_PS resampled inside every window, and the two halves of every window.
    block = max(round(BLOCK_PS*1000/(settings['LOGINTERVAL']*settings['TIMESTEP_FS'])), 1)
    profiles, trials = [], []
    for _ in range(BOOTSTRAPS):
        drawn = []
        for x in samples:
            parts = np.array_split(x, max(len(x)//block, 1))
            drawn.append(np.concatenate([parts[i] for i in rng.integers(len(parts), size=len(parts))]))
        profiles.append(wham(centers, drawn, k, kT, edges)[1])
        trials.append(points(r, profiles[-1]))
    result.update(barrier_error_eV=float(np.std([t['barrier_eV'] for t in trials])),
                  dG_error_eV=float(np.std([t['dG_eV'] for t in trials])))
    for name, half in (('first', lambda x: x[:len(x)//2]), ('second', lambda x: x[len(x)//2:])):
        halves = wham(centers, [half(x) for x in samples], k, kT, edges)[1]
        result[f'barrier_{name}_half_eV'] = points(r, halves)['barrier_eV']
    shares = [np.histogram(x, edges)[0]/len(x) for x in samples]
    order = np.argsort(centers)
    result['smallest_overlap'] = float(min(np.minimum(shares[i], shares[j]).sum() for i, j in zip(order, order[1:])))
    # What the run sampled over its reactant windows and in the window at the top.
    top_window = windows[int(np.argmin(np.abs(centers-result['r_top_A'])))]
    masks = dict(reactant=np.isin(window, [w for w, c in zip(windows, centers) if c >= REACTANT_MIN]),
                 top=window == top_window)
    for name, mask in masks.items():
        result[f'U_{name}_SHE_V'] = float(column['U_SHE_V'][mask].mean())
        result[f'Q_{name}_e'] = float(column['charge_e'][mask].mean())
        if 'water_H3O' in rows[0]:
            result[f'water_protons_{name}'] = float(np.mean([float(row['water_H3O'])-float(row['water_OH'])
                                                             for row, use in zip(rows, mask) if use]))
    held = [float(row['electrode_share']) for row in rows if row.get('electrode_share')]
    if held:
        result['smallest_electrode_share'] = float(min(held))
    zero = int(np.argmin(np.abs(r-result['r_reactant_A'])))
    shifted = [p-p[zero] for p in profiles if np.isfinite(p[zero])] or [np.full(len(r), np.nan)]
    error = np.ma.masked_invalid(shifted).std(axis=0).filled(np.nan)
    with (folder/'profile.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['distance_A', 'F_eV', 'error_eV'])
        writer.writerows((f'{x:.3f}', f'{y-f[zero]:.5f}', f'{e:.5f}') for x, y, e in zip(r, f, error) if np.isfinite(y))
    return result


def main():
    root, rng = Path(OUTPUT_ROOT), np.random.default_rng(SEED)
    states = [str(atoms.info.get('state', '?')) for atoms in read(ATOMS_FILE, index=':')] if ATOMS_FILE else None
    folders = sorted((path.parent for path in root.glob('umbrella_*/replica_*/md.csv')),
                     key=lambda p: (int(p.parent.name.split('_')[1]), int(p.name.split('_')[1])))
    print('frame/replica state windows '+' '.join(f'{title:>{int(form.lstrip("+").split(".")[0])}s}'
                                                  for title, _, form in TABLE), flush=True)
    results = []
    for folder in folders:
        frame, replica = int(folder.parent.name.split('_')[1]), int(folder.name.split('_')[1])
        result = analyze(folder, rng) if (folder/'run.json').exists() else None
        if result is None:
            print(f'{frame:5d}/{replica}: no profile (fewer than 3 sampling windows, or none on one side)', flush=True)
            continue
        result.update(frame=frame, replica=replica, state=states[frame] if states else '?')
        results.append(result)
        print(f'{frame:5d}/{replica:<7d} {result["state"]:5s} {result["windows"]:7d} '
              + ' '.join(f'{result.get(key, float("nan")):{form}}' for _, key, form in TABLE), flush=True)
    summary = dict(runs=results, states={})
    for state in sorted(set(result['state'] for result in results)):
        mine = [result for result in results if result['state'] == state]
        entry = dict(runs=len(mine))
        for key in ('barrier_eV', 'dG_eV', 'U_reactant_SHE_V', 'Q_reactant_e'):
            values = np.array([result[key] for result in mine])
            entry[key] = [float(values.mean()), float(values.std(ddof=1)) if len(mine) > 1 else None]
        summary['states'][state] = entry
        text = ', '.join(f'{name} {entry[key][0]:+.2f}'+(f' +- {entry[key][1]:.2f}' if len(mine) > 1 else '')+unit
                         for name, key, unit in (('barrier', 'barrier_eV', ' eV'), ('dG', 'dG_eV', ' eV'),
                                                 ('<U>', 'U_reactant_SHE_V', ' V vs SHE'),
                                                 ('<Q>', 'Q_reactant_e', ' e')))
        print(f'state {state}, {len(mine)} runs (mean and scatter of the runs): {text}', flush=True)
    (root/'umbrella_summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
