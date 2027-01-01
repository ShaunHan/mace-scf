"""Molecular dynamics at a constant electrode potential, NVTPhi: nuclei and the charge of the electrode."""
import weakref

import numpy as np
from ase import units
from ase.md.langevin import Langevin
from ase.md.md import MolecularDynamics
from ase.parallel import DummyMPI, world
from ase.utils import IOContext

from mace_scf.calculators.volt import SHE_ABSOLUTE_V


class NVTPhiMixin:
    """Thermopotentiostat on the electrode charge Q at cell voltage V* (Deissenbeck et al., PRL 126, 136803).

    Before every step Q makes the Ornstein-Uhlenbeck move Q' = Q - C0 (V - V*) (1 - g) + sqrt(kT C0 (1 - g^2)) xi,
    g = exp(-dt/tauphi). A target U* vs SHE runs at V* = 4.44 V + U* - <Delta>, Delta = WF - eV, with <Delta> given
    (she_offset) or averaged over alignment_time. C0 is the capacitance (e/V) and tauphi the time constant of the charge;
    thermostat and options go to the dynamics of the nuclei.
    """

    def __init__(self, atoms, timestep, temperature_K, target_potential=None, C0=0.05, tauphi=100.0 * units.fs,
                 cell_voltage=None, she_offset=None, alignment_time=1000.0 * units.fs,
                 counter_charge_key="counter_charge", total_charge_key="total_charge", logfile=None, loginterval=1,
                 communicator=world, rng=None, thermostat=None, **options):
        if not np.isfinite([C0, tauphi]).all() or C0 <= 0.0 or tauphi <= 0.0:
            raise ValueError("C0 and tauphi must be finite and positive")
        if not np.isfinite(temperature_K) or temperature_K < 0.0:
            raise ValueError("temperature_K must be finite and nonnegative")
        if (cell_voltage is None) == (target_potential is None):
            raise ValueError("Give exactly one of target_potential (V vs SHE) or cell_voltage (V*)")
        if cell_voltage is not None and she_offset is not None:
            raise ValueError("she_offset only converts a target_potential; cell_voltage is already absolute")
        for value in (target_potential, cell_voltage, she_offset):
            if value is not None and not np.isfinite(value):
                raise ValueError("Potential settings must be finite")
        if not alignment_time >= 0.0:
            raise ValueError("alignment_time must be nonnegative")
        # stored before the constructor of ASE, which can call todict
        self._phi_kbt = units.kB * float(temperature_K)
        self.target_potential = None if target_potential is None else float(target_potential)
        self.capacitance = float(C0)
        self.time_constant = float(tauphi)
        self.counter_charge_key = counter_charge_key
        self.total_charge_key = total_charge_key
        self.cell_voltage = None if cell_voltage is None else float(cell_voltage)
        self.alignment_time = float(alignment_time)
        # Delta is averaged until aligned; a given she_offset or cell_voltage is aligned from the start.
        self.aligned = cell_voltage is not None or she_offset is not None or alignment_time == 0.0
        self.mean_offset = None if she_offset is None else float(she_offset)
        self.averaged_time = self.sampled_offset = self.sampled_time = 0.0
        self.frozen = False
        super().__init__(atoms, timestep, logfile=None, loginterval=loginterval, **(thermostat or {}), **options)
        self._phi_comm = DummyMPI() if communicator is None else communicator
        self._phi_rng = np.random if rng is None else rng
        if counter_charge_key not in atoms.info:
            atoms.info[counter_charge_key] = -float(atoms.info.get(total_charge_key, 0.0))
        self._set_counter_charge(self._counter_charge())
        if atoms.calc is None:
            raise RuntimeError("NVTPhi dynamics requires an attached calculator")
        atoms.get_forces(md=True)
        if self.mean_offset is None and self.cell_voltage is None:
            self.mean_offset = self._observation("she_offset")
        if logfile:
            self.attach(self.closelater(NVTPhiMDLogger(self, atoms, logfile)), loginterval)

    def _counter_charge(self):
        value = self.atoms.info.get(self.counter_charge_key, 0.0)
        return float(np.asarray(value).reshape(-1)[0])

    def _set_counter_charge(self, value):
        value = float(np.asarray(value).reshape(-1)[0])
        old_counter = self.atoms.info.get(self.counter_charge_key)
        old_total = self.atoms.info.get(self.total_charge_key)
        changed = (old_counter is None or old_total is None
                   or float(np.asarray(old_counter).reshape(-1)[0]) != value
                   or float(np.asarray(old_total).reshape(-1)[0]) != -value)
        self.atoms.info[self.counter_charge_key] = value
        self.atoms.info[self.total_charge_key] = -value
        if changed and self.atoms.calc is not None:
            self.atoms.calc.reset()

    def _observation(self, key):
        results = self.atoms.calc.results
        if key not in results:
            raise RuntimeError(f"NVTPhi needs the calculator result {key!r}: use "
                               "MACEVoltCalculator(..., constant_potential=True)")
        value = float(np.asarray(results[key]).reshape(-1)[0])
        if not np.isfinite(value):
            raise FloatingPointError(f"Nonfinite {key}")
        return value

    @property
    def electrode_charge(self):
        return -self._counter_charge()

    @property
    def target_cell_voltage(self):
        """V* in volts: fixed, or 4.44 V + U* - <Delta> (frozen after alignment)."""
        if self.cell_voltage is not None:
            return self.cell_voltage
        return SHE_ABSOLUTE_V + self.target_potential - self.mean_offset

    @property
    def sampled_potential(self):
        """<U> vs SHE in volts of the steps at fixed V*, V* + <Delta> - 4.44 V; None before the first."""
        if not self.sampled_time:
            return None
        return self.target_cell_voltage + self.sampled_offset - SHE_ABSOLUTE_V

    def grand_potential(self):
        """Omega = E - e V* Q in eV, for the current state (restraints excluded)."""
        energy = self.atoms.get_potential_energy(apply_constraint=False)
        return float(energy) - self.target_cell_voltage * self.electrode_charge

    def _normal(self):
        value = np.asarray([self._phi_rng.standard_normal()], dtype=float)
        self._phi_comm.broadcast(value, 0)
        return float(value[0])

    def _update_charge(self):
        """One OU step of Q at fixed R, with the cached evaluation at (R, Q)."""
        voltage = self._observation("cell_voltage")
        if self.frozen:
            return
        offset = self._observation("she_offset")
        if not self.aligned:
            # The time average of Delta over alignment_time at constant potential, then frozen in V*.
            self.averaged_time += self.dt
            self.mean_offset += self.dt / self.averaged_time * (offset - self.mean_offset)
            self.aligned = self.averaged_time >= self.alignment_time-.5*self.dt
        else:
            # At fixed V*, the average of Delta that gives the potential the run samples.
            self.sampled_time += self.dt
            self.sampled_offset += self.dt / self.sampled_time * (offset - self.sampled_offset)
        decay = np.exp(-self.dt / self.time_constant)
        charge = self.electrode_charge
        charge -= self.capacitance * (voltage - self.target_cell_voltage) * (1.0 - decay)
        charge += np.sqrt(self._phi_kbt * self.capacitance * (1.0 - decay * decay)) * self._normal()
        self._set_counter_charge(-charge)

    def todict(self):
        return {
            **super().todict(),
            "target_potential_V_SHE": self.target_potential,
            "cell_voltage_V": self.cell_voltage,
            "target_cell_voltage_V": self.target_cell_voltage,
            "she_offset_V": self.mean_offset,
            "aligned": self.aligned,
            "averaged_time_fs": self.averaged_time / units.fs,
            "alignment_time_fs": self.alignment_time / units.fs,
            "sampled_time_fs": self.sampled_time / units.fs,
            "capacitance_e_per_V": self.capacitance,
            "time_constant_fs": self.time_constant / units.fs,
            "counter_charge_key": self.counter_charge_key,
            "total_charge_key": self.total_charge_key,
        }

    def potentiostat_state(self):
        """Restart record of the controller (the averages of Delta, their times and the flag)."""
        return dict(mean_offset=self.mean_offset, aligned=self.aligned, averaged_time=self.averaged_time,
                    sampled_offset=self.sampled_offset, sampled_time=self.sampled_time)

    def restore_potentiostat_state(self, state):
        self.mean_offset = None if state["mean_offset"] is None else float(state["mean_offset"])
        self.aligned = bool(state["aligned"])
        self.averaged_time = float(state.get("averaged_time", 0.0))
        self.sampled_offset = float(state.get("sampled_offset", 0.0))
        self.sampled_time = float(state.get("sampled_time", 0.0))


class NVTPhiLangevin(NVTPhiMixin, Langevin):
    """Langevin nuclei plus the thermopotentiostat charge; one evaluation per step."""

    def __init__(self, atoms, timestep, temperature_K, friction, target_potential=None, rng=None, **options):
        super().__init__(atoms, timestep, temperature_K, target_potential, rng=rng, thermostat=dict(
            temperature_K=temperature_K, friction=friction, rng=rng), **options)

    def step(self, forces=None):
        # Forces and voltage of the cached evaluation at (R_n, Q_n).
        if forces is None:
            forces = self.atoms.get_forces(md=True)
        self._update_charge()
        # Half kick with F(R_n, Q_n), drift, ONE evaluation at (R_n+1, Q_n+1).
        return Langevin.step(self, forces)


class NVTPhiVelocityVerlet(NVTPhiMixin, MolecularDynamics):
    """Velocity Verlet nuclei; the potentiostat charge is the only thermostat."""

    def step(self, forces=None):
        atoms = self.atoms
        if forces is None:
            forces = atoms.get_forces(md=True)
        self._update_charge()  # at fixed R_n, with V(R_n, Q_n)
        momenta = atoms.get_momenta() + 0.5 * self.dt * forces
        masses = atoms.get_masses()[:, None]
        old_positions = atoms.get_positions()
        atoms.set_positions(old_positions + self.dt * momenta / masses)
        if atoms.constraints:
            momenta = (atoms.get_positions() - old_positions) * masses / self.dt
        atoms.set_momenta(momenta, apply_constraint=False)
        forces = atoms.get_forces(md=True)  # the step's single evaluation
        atoms.set_momenta(atoms.get_momenta() + 0.5 * self.dt * forces, apply_constraint=True)
        return forces


class NVTPhiMDLogger(IOContext):
    """Energies, temperature, electrode charge and the three voltages.

    V is the controlled cell voltage, V* its target, WF the solution-side work
    function (U_SHE = WF/e - 4.44 V) and Delta = WF - eV. Omega = E - e V* Q.
    No column triggers an additional electronic evaluation.
    """

    def __init__(self, dyn, atoms, logfile, header=True, mode="a", comm=world):
        self.dyn = weakref.proxy(dyn)
        self.atoms = atoms
        self.logfile = self.openfile(file=logfile, mode=mode, comm=comm)
        columns = ("Time[ps]", "Epot[eV]", "Omega[eV]", "Ekin[eV]", "T[K]", "Q[e]",
                   "V[V]", "V*[V]", "WF[eV]", "U_SHE[V]", "Delta[V]")
        self.fmt = "%-10.4f %16.6f %16.6f %12.4f %8.1f %12.6f %10.5f %10.5f %10.5f %10.5f %10.5f\n"
        if header:
            self.logfile.write(" ".join(f"{c:>12s}" for c in columns) + "\n")

    def __del__(self):
        self.close()

    def __call__(self):
        results = self.atoms.calc.results
        epot = self.atoms.get_potential_energy(apply_constraint=False)
        voltage = float(results["cell_voltage"])
        wf = float(results["work_function"])
        self.logfile.write(self.fmt % (
            self.dyn.get_time() / (1000.0 * units.fs), epot, self.dyn.grand_potential(),
            self.atoms.get_kinetic_energy(), self.atoms.get_temperature(), self.dyn.electrode_charge,
            voltage, self.dyn.target_cell_voltage, wf, wf - 4.44, float(results["she_offset"])))
        self.logfile.flush()
