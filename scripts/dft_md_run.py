#!/usr/bin/env python3
"""Constant potential DFT-MD of Pt(111) in water with VASP: run RUN_INDEX of run_nvtphi_md.py (P2), with VASP and the
counter charge plug-in of scripts/dft_runs.py in place of MACE-VOLT.

Every quantity comes from the VASP run, read as collect_vasp_data.py reads it: the energy and the forces of the plug-in
run, the Fermi level mu (OUTCAR) and the vacuum potential (LOCPOT). The plug-in also saves dE/dQ_cc, the derivative of
its energy with respect to the counter charge. As in MACE-VOLT, NVTPhiLangevin holds the cell voltage
V = -mu/e - dE/dQ_cc, and every step records WF = vacuum potential - mu, U = WF/e - 4.44 V and Delta = WF - eV.

The run is P2's run RUN_INDEX: its start frame, wall, FixCom, NVTPhiLangevin settings, random numbers and target U* vs
SHE. Both runs hold V* = 4.44 V + U* - <Delta>: P2 with the <Delta> of MACE-VOLT (its DELTA_Q0), this run with the
<Delta> of VASP, averaged over its first ALIGN_PS and then fixed (SHE_OFFSET = None). md.csv has P2's columns but
electrode_share.
Every TRAINING_INTERVAL steps, the step is a full single point of dft_runs.py, written to
OUTPUT/training/vasp_<5j>/output_<i> for collect_vasp_data.py (BASE_PATH = OUTPUT/training).
No VASP run is retried: an unconverged step stops the run, and a new start continues from the last frame of md.traj.
"""
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.vasp import Vasp
from ase.constraints import FixCom, Hookean
from ase.geometry import get_distances
from ase.io import read
from ase.io.trajectory import Trajectory
from pymatgen.io.vasp import Locpot

# ------------------------------ user settings ------------------------------ #
ATOMS_FILE = 'PtOH_111_md_start.xyz'        # P2's start frames
RUN_INDEX = 0                               # the P2 run: its start frame, U* and random numbers
U_MIN, U_MAX, N_RUNS = 0.28, 0.78, 20       # V vs SHE: P2's ladder of U*
SHE_OFFSET = None                           # V: None averages Delta over ALIGN_PS; a number is <Delta> (P2's
ALIGN_PS = 1.0                              # DELTA_Q0 holds P2's V*)
CAPACITANCE, TAUPHI_FS = 0.05, 100.0        # as P2
TEMPERATURE_K, TIMESTEP_FS, FRICTION_PER_FS = 300.0, 0.5, 0.01
DURATION_PS = 10.0                          # 2e4 steps
SEED = 7777                                 # P2's
WALL_GAP, WALL_K = 6.0, 10.0                # A, eV/A^2: P2's wall above the water of the start frame
TRAINING_INTERVAL = 200                     # steps between training frames
OUTPUT = 'dft_md'
COMMAND = 'env PYTHONPATH="$VASP_PLUGIN_PYTHONPATH" mpirun -x PYTHONPATH vasp_std'
SCF_DENSITY_TOL = 2e-3                      # as dft_runs.py: largest rms(c) of the last SCF steps
DIPOLE_DRIFT_TOL = 2e-3                     # as dft_runs.py: eA, largest change of the plug-in dipole at the end
SHE_ABSOLUTE_V = 4.44                       # absolute SHE potential (Trasatti, IUPAC)
# -------------------------------------------------------------------------- #
# The single points: make_vasp_calculator of scripts/dft_runs.py for a slab with the plug-in.
INCAR = dict(xc='rpbe', encut=550, algo='normal', ibrion=-1, nsw=0, isif=2, ncore=32, ediff=1e-6, isym=0, amix=0.1,
             bmix=0.5, amin=0.01, lmaxmix=4, lreal='auto', ismear=-1, sigma=0.1, ivdw=11, prec='normal', istart=0,
             icharg=2, nelmdl=-12, ispin=1, nelm=300, lwave=False, lasph=True, lorbit=11, lcharg=True, laechg=True,
             lvtot=False, lvhar=True, ldipol=False, idipol=0, efield=0., command=COMMAND,
             custom={'plugins/local_potential': '.TRUE.', 'wrt_potential': 'hartree ionic',
                     'plugins/force_and_stress': '.TRUE.', 'lvacpotav': '.FALSE.'})
COLUMNS = ['step', 'time_ps', 'charge_e', 'temperature_K', 'energy_eV', 'work_function_eV', 'fermi_level_eV',
           'vacuum_potential_V', 'dE_dQ_V', 'drop_V', 'U_SHE_V', 'ions']


def dft_frame(atoms, q):
    """The frame and dft_metadata.json of a dft_runs.py single point at electrode charge q, with the plug-in at every q:
    the dipole plane moved to 0.5 and every atom within half a cell of it."""
    frame = Atoms(atoms.numbers, atoms.positions, cell=atoms.cell, pbc=True)   # no velocities in the POSCAR
    origin = (atoms.info['dipole_correction_fraction'] + .5) % 1.
    frame.positions -= origin * frame.cell[2]
    frame.positions -= np.floor(frame.get_scaled_positions(wrap=False)[:, 2] + .5)[:, None] * frame.cell[2]
    return frame, dict(schema='mace_volt_cdce_v2', slab_axis=2, total_charge=q, counter_charge=-q,
                       counter_charge_width=float(atoms.info['counter_charge_width']), external_field=[0., 0., 0.],
                       plugin=True, config_type='slab',
                       counter_charge_zfrac=(float(atoms.info['counter_charge_fraction']) - origin) % 1.,
                       dipole_correction_zfrac=0.5)


def electronic_problem(outdir, outcar_text, plugin):
    """Why the electronic state of a run is not converged, or None."""
    if 'aborting loop because EDIFF is reached' not in outcar_text:
        return 'EDIFF not reached'
    residuals = [float(line.split()[7]) for line in (outdir/'OSZICAR').read_text().splitlines()
                 if len(line.split()) == 8 and line.split()[0][-1] == ':']
    if residuals and max(residuals[-3:]) > SCF_DENSITY_TOL:
        return f'density residual rms(c) {max(residuals[-3:]):.1e}'
    if plugin and (outdir/'plugin_scf.csv').is_file():
        dipoles = np.loadtxt(outdir/'plugin_scf.csv', delimiter=',', skiprows=1, ndmin=2)[-6:, 1]
        if np.ptp(dipoles) > DIPOLE_DRIFT_TOL:
            return f'plug-in dipole drifts by {np.ptp(dipoles):.1e} eA over its last callbacks'
    return None


# The vacuum potential of collect_vasp_data.py.
def vacuum_potential(atoms, planar, axis, correction, field):
    """The vacuum potential just below the dipole correction plane, and its spread over the vacuum.

    As LVACPOTAV, it averages the planar potential over the vacuum planes at least 3 A above the outermost atom
    whose field, the applied field removed, is below 0.1 eV/A. The applied field is carried to the plane, so that
    V(z) + field * (distance to the plane) is the same at every vacuum plane.
    """
    normal = np.linalg.inv(atoms.cell.array)[:, axis]
    length = 1.0 / np.linalg.norm(normal)
    below = (correction - np.arange(len(planar)) / len(planar)) % 1.0 * length
    top = np.min((correction - atoms.get_scaled_positions(wrap=False)[:, axis]) % 1.0) * length
    level = planar + field * below
    gradient = (np.roll(level, -1) - np.roll(level, 1)) / (2 * length / len(planar))
    vacuum = (below > length / len(planar)) & (below < top - 3.0) & (np.abs(gradient) < 0.1)
    if not vacuum.any():
        raise ValueError("No field-free vacuum above the slab; enlarge the vacuum")
    return float(level[vacuum].mean()), float(np.ptp(level[vacuum]))


class VaspRun(Calculator):
    """One VASP run with the counter charge plug-in per evaluation, at the electrode charge in atoms.info."""

    implemented_properties = ['energy', 'free_energy', 'forces', 'fermi_level', 'vacuum_potential', 'work_function',
                              'cell_voltage', 'she_offset']

    def __init__(self, start):
        Calculator.__init__(self)
        probe = Vasp(**INCAR, directory=str(Path(OUTPUT) / 'step'))
        probe.initialize(start)
        self.neutral = float(probe.default_nelect_from_ppp())       # as dft_runs.py: NELECT = neutral - Q
        self.kpts = np.maximum(1, np.rint(np.linalg.norm(np.linalg.inv(start.cell.array).T, axis=1) / .025)).astype(int)
        self.kpts[2] = 1                                            # dft_runs.py's k points for a slab
        # VASP's default NBANDS of the neutral cell, the same at every charge so that a step reads the last WAVECAR.
        self.nbands = max(round(self.neutral + 2) // 2 + max(len(start) // 2, 3), int(.6 * self.neutral))
        self.step, self.fresh = 0, True        # the driver sets step, the MD step of the next evaluation

    def settings(self, q, fresh, training, directory):
        """The single point at NELECT = neutral - q, writing its orbitals for the next step. An MD step writes no
        density files or projections; one that is not fresh starts from the orbitals of the last."""
        settings = dict(INCAR, kpts=self.kpts, nbands=self.nbands, nelect=self.neutral - q, lwave=True,
                        directory=str(directory))
        if not training:
            settings.update(lorbit=None, lcharg=False, laechg=False)
        if not fresh:
            settings.update(istart=1, icharg=0, nelmdl=0)
        return settings

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        root, q = Path(OUTPUT), round(float(self.atoms.info['total_charge']), 6)
        training = self.step % TRAINING_INTERVAL == 0 and not self.fresh
        directory = root / 'step'
        if training:
            index = sum(1 for path in (root / 'training').glob('vasp_*/output_*') if path.name[7:].isdigit())
            folder = root / 'training' / f'vasp_{5 * (index // 5)}' / f'output_{index % 5}'
            directory = folder.with_name(folder.name + '.running')
            shutil.rmtree(directory, ignore_errors=True)            # left by a run that stopped inside this step
        directory.mkdir(parents=True, exist_ok=True)
        frame, meta = dft_frame(self.atoms, q)
        meta.update(neutral_nelect=self.neutral, nelect=self.neutral - q, source_index=self.step)
        (directory / 'dft_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
        (directory / 'vasp_plugin.py').write_text(PLUGIN, encoding='utf-8')
        frame.calc = calc = Vasp(**self.settings(q, self.fresh or training, training, directory))
        energy = frame.get_potential_energy(force_consistent=True)
        problem = electronic_problem(directory, (directory / 'OUTCAR').read_text(errors='replace'), True)
        if problem is not None:
            raise RuntimeError(f'MD step {self.step}: VASP did not converge in {directory} ({problem}). No retry: '
                               'start the script again to continue from the last frame of md.traj')
        with np.load(directory / 'plugin_observables.npz') as observables:
            forces, derivative = observables['expected_forces'][calc.resort], float(observables['dE_dQcc'])
        mu = float(calc.get_fermi_level())
        planar = np.asarray(Locpot.from_file(str(directory / 'LOCPOT')).get_average_along_axis(2))
        vacuum = vacuum_potential(frame, planar, 2, 0.5, 0.)[0]
        if training:
            (directory / 'WAVECAR').replace(root / 'step' / 'WAVECAR')     # the next step starts from it
            directory.rename(folder)
        self.fresh = False
        voltage, phi = -mu - derivative, vacuum - mu
        self.results = dict(energy=energy, free_energy=energy, forces=forces, fermi_level=mu, vacuum_potential=vacuum,
                            work_function=phi, cell_voltage=voltage, she_offset=phi - voltage)


def ions(atoms):
    """The number of O that do not hold two H, every H counted on its nearest O: 0 in water."""
    o, h = (atoms.positions[atoms.numbers == z] for z in (8, 1))
    owner = get_distances(h, o, cell=atoms.cell, pbc=atoms.pbc)[1].argmin(axis=1)
    return int((np.bincount(owner, minlength=len(o)) != 2).sum())


def simulate():
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from mace_scf.md import NVTPhiLangevin
    root = Path(OUTPUT)
    root.mkdir(parents=True, exist_ok=True)
    traj_path, csv_path = root / 'md.traj', root / 'md.csv'
    resume = traj_path.exists() and len(Trajectory(traj_path)) > 0
    frames = read(ATOMS_FILE, index=':')
    start = frames[RUN_INDEX % len(frames)]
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
    # P2's wall above the water and FixCom.
    water = np.flatnonzero(np.isin(atoms.numbers, [1, 8]))
    wall = start.positions[water, 2].max() + WALL_GAP
    atoms.set_constraint([Hookean(a1=int(i), a2=(0., 0., 1., -wall), k=WALL_K) for i in water] + [FixCom()])
    rng = np.random.default_rng([SEED, RUN_INDEX, step])
    if not atoms.get_momenta().any():
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE_K, rng=rng)
        Stationary(atoms)
    atoms.calc = calc = VaspRun(start)
    calc.step = step
    target = float(np.linspace(U_MIN, U_MAX, N_RUNS)[RUN_INDEX])
    dyn = NVTPhiLangevin(atoms, TIMESTEP_FS * units.fs, temperature_K=TEMPERATURE_K,
                         friction=FRICTION_PER_FS / units.fs, target_potential=target, she_offset=SHE_OFFSET,
                         alignment_time=ALIGN_PS * 1000 * units.fs, C0=CAPACITANCE, tauphi=TAUPHI_FS * units.fs,
                         fixcm=False, rng=rng)
    if resume:
        dyn.restore_potentiostat_state(info['potentiostat'])     # the average of Delta so far, or the fixed one
    dyn.nsteps = step
    kept = [line for line in csv_path.read_text().splitlines()[1:] if int(line.split(',')[0]) <= step] if resume else []
    csv_path.write_text('\n'.join([','.join(COLUMNS)] + kept) + '\n')
    print(f'run {RUN_INDEX}: frame {RUN_INDEX % len(frames)} of {ATOMS_FILE}, U* = {target:+.4f} V vs SHE, wall at '
          f'{wall:.2f} A, from MD step {step}', flush=True)
    with ExitStack() as stack:
        stream = stack.enter_context(csv_path.open('a', buffering=1))
        trajectory = stack.enter_context(Trajectory(traj_path, 'a'))
        last = step if resume else -1

        def record():
            nonlocal last
            n = dyn.nsteps
            if n > last:
                last, r = n, calc.results
                phi, v = r['work_function'], r['cell_voltage']
                row = [n, n * TIMESTEP_FS / 1000., dyn.electrode_charge, atoms.get_temperature(), r['energy'], phi,
                       r['fermi_level'], r['vacuum_potential'], v, phi - v, phi - SHE_ABSOLUTE_V, ions(atoms)]
                stream.write(','.join(f'{x:.10g}' for x in row) + '\n')
                atoms.info.update(md_step=n, potentiostat=dyn.potentiostat_state())
                held = atoms.constraints
                atoms.constraints = []                   # frames without the wall and FixCom, as P2
                trajectory.write(atoms)
                atoms.constraints = held
            calc.step = n + 1                            # the next evaluation is that of MD step n + 1

        dyn.attach(record, interval=1)
        record()
        dyn.run(max(round(DURATION_PS * 1000 / TIMESTEP_FS) - step, 0))


# The counter charge plug-in of scripts/dft_runs.py, with one addition: dE/dQ_cc in plugin_observables.npz.
PLUGIN = r'''
import json
from pathlib import Path
import numpy as np

C = globals().get("C") or json.loads(Path("dft_metadata.json").read_text())
K = 1.0 / 0.005526349406  # eV Angstrom / e^2.
_geometry = None
_last = None
_first = True
_calls = 0


def write_grid(filename, constants, values):
    lines = Path("POSCAR").read_text().splitlines()
    coordinate_line = 6 if all(x.isdigit() for x in lines[5].split()) else 7
    coordinate_line += lines[coordinate_line].strip().lower().startswith('s')
    header = lines[:coordinate_line + 1 + constants.number_ions]
    flat = values.ravel(order="F")
    end = flat.size // 5 * 5
    with open(filename, "w") as stream:
        stream.write("\n".join(header) + "\n\n" + " ".join(map(str, values.shape)) + "\n")
        np.savetxt(stream, flat[:end].reshape(-1, 5), fmt="%.11E")
        if end < flat.size:
            np.savetxt(stream, flat[end:][None, :], fmt="%.11E")


def geometry(c):
    """Unit Gaussian source on the FFT grid and at the ions, slab sawtooth."""
    global _geometry
    if _geometry is not None:
        return _geometry
    axis = C["slab_axis"]
    cell = np.asarray(c.lattice_vectors)
    inverse = np.linalg.inv(cell)
    normal = inverse[:, axis] / np.linalg.norm(inverse[:, axis])
    length = cell[axis] @ normal
    volume = abs(np.linalg.det(cell))
    valence = np.asarray(c.ZVAL)[np.asarray(c.ion_types, dtype=int)]
    counter = float(c.NELECT) - float(valence.sum())
    if not np.isclose(counter, C['counter_charge'], atol=1e-6, rtol=0):
        raise ValueError('NELECT and the requested counter charge disagree')
    C['counter_charge'] = counter
    shape = np.asarray(c.charge_density).shape
    sheet = "counter_charge_center" not in C
    if sheet:
        center = np.zeros(3)
        center[axis] = C[f"counter_charge_{'xyz'[axis]}frac"]
    else:
        center = np.asarray(C["counter_charge_center"]) @ inverse
    axes = [axis] if sheet else [0, 1, 2]
    modes = np.stack(np.meshgrid(*[np.fft.fftfreq(n, 1. / n) if j in axes else [0.]
                                   for j, n in enumerate(shape)], indexing="ij"), -1)
    k = 2 * np.pi * modes @ inverse.T
    k2 = (k * k).sum(-1)
    unit = np.exp(-0.5 * C["counter_charge_width"]**2 * k2 - 2j * np.pi * modes @ center) / volume
    for j in axes:
        if shape[j] % 2 == 0:
            unit[modes[..., j] == -(shape[j] // 2)] = 0.0  # no Nyquist mode
    phi = np.zeros_like(unit)
    np.divide(-K * unit, k2, out=phi, where=k2 > 0)
    size = np.prod(unit.shape)
    rho_grid = np.fft.ifftn(size * unit).real
    phi_grid = np.fft.ifftn(size * phi).real
    z = np.arange(shape[axis]) / shape[axis]
    ramp = ((z + 0.5) % 1.0 - 0.5) * length
    ramp[np.isclose(z, 0.5, rtol=0, atol=1e-12)] = 0.0
    broadcast = [1, 1, 1]
    broadcast[axis] = shape[axis]
    ramp = ramp.reshape(broadcast)
    pcc = volume * np.mean(rho_grid * ramp)
    self_energy = -0.5 * volume * np.vdot(unit, phi).real
    # Exact Fourier sums at the ions over the modes the Gaussian retains.
    keep = np.abs(unit.reshape(-1)) * volume > np.exp(-36.)
    phase = np.exp(2j * np.pi * np.asarray(c.positions) @ modes.reshape(-1, 3)[keep].T)
    phi_ion = (phase @ phi.reshape(-1)[keep]).real
    grad_ion = (phase @ (1j * k.reshape(-1, 3)[keep] * phi.reshape(-1)[keep, None])).real
    zion = ((np.asarray(c.positions)[:, axis] + 0.5) % 1 - 0.5) * length
    _geometry = (axis, normal, volume, ramp, rho_grid, phi_grid, pcc, self_energy,
                 zion, phi_ion, grad_ion, valence)
    return _geometry


def correction(constants):
    """Total dipole, sawtooth slope, added potential and energy correction."""
    (axis, normal, volume, ramp, rho_cc, phi_cc, pcc, self_energy,
     zion, phi_ion, grad_ion, valence) = geometry(constants)
    q = C["counter_charge"]
    density = np.asarray(constants.charge_density)
    planar = density.mean(axis=tuple(j for j in range(3) if j != axis))
    p = float(valence @ zion - np.mean(planar * ramp.reshape(-1)))
    total_dipole = p + q * pcc
    field = float(np.asarray(C["external_field"]) @ normal)
    slope = field - K * total_dipole / volume
    delta = q * phi_cc + slope * ramp
    # Complete VASP's electron contribution with the ionic, source self-energy
    # and density-dependent dipole double-counting terms.
    energy = (-valence @ (q * phi_ion + slope * zion) + q * q * self_energy - field * q * pcc
              - 0.5 * K / volume * total_dipole**2 + K / volume * total_dipole * q * pcc)
    return p, slope, delta, energy


def local_potential(constants, additions):
    global _first, _last, _calls
    if _first:
        # ICHARG=2 starts from the superposition of atomic densities.
        # Capture its bare electrostatic potential before any plugin addition;
        # a continuation from CHGCAR keeps the one of its first attempt.
        if not Path("LOCPOT_proto").exists():
            write_grid("LOCPOT_proto", constants, np.asarray(constants.hartree_potential)
                       + np.asarray(constants.ion_potential))
        _first = False
    if not C["plugin"]:
        return
    p, slope, delta, energy = correction(constants)
    additions.total_potential += delta
    additions.total_energy += float(energy)
    _last = (p, delta.copy())
    mode = 'w' if _calls == 0 else 'a'
    with open('plugin_scf.csv', mode) as stream:
        if _calls == 0:
            stream.write('callback,electrode_dipole_eA,electron_count,correction_energy_eV\n')
        stream.write(f'{_calls},{p:.12g},{np.asarray(constants.charge_density).mean():.12g},{energy:.12g}\n')
    _calls += 1


def force_and_stress(constants, additions):
    # The final force callback supplies the final density. The last potential
    # callback can be a trial state under a direct electronic optimizer.
    previous_p, previous_delta = _last
    (axis, normal, volume, ramp, rho_cc, phi_cc, pcc, self_energy,
     zion, phi_ion, grad_ion, valence) = geometry(constants)
    q = C["counter_charge"]
    p, slope, delta, _ = correction(constants)
    force = valence[:, None] * (q * grad_ion + slope * normal)
    additions.forces += force
    # dE/dQ_cc of the final density: the energy of a unit counter charge in the
    # potential of the electrons, the point ions, the counter charge and the
    # slab correction (Hellmann-Feynman).
    dE_dQcc = (np.mean(np.asarray(constants.charge_density) * phi_cc) - valence @ phi_ion
               + 2 * q * self_energy - slope * pcc)
    np.savez("plugin_observables.npz", dE_dQcc=float(dE_dQcc), electrode_dipole=p,
             callback_dipole=previous_p, nelect=float(np.asarray(constants.charge_density).mean()),
             plugin_profile=delta.mean(axis=tuple(j for j in range(3) if j != axis)),
             callback_plugin_profile=previous_delta.mean(axis=tuple(j for j in range(3) if j != axis)),
             expected_forces=np.asarray(constants.forces) + force)
'''


if __name__ == '__main__':
    simulate()
