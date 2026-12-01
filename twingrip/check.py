"""The Grip Health Check as a procedure, run on simulated bumped cells.

1. Close both pads gently until they press with the usual force, moving the
   checked arm along the grip axis as needed. A bumped arm would otherwise miss
   the part or crush it.
2. Probe the part, estimate what is still wrong, and correct the arm's idea of
   where its base is.
3. Repeat step 2: once nearly corrected, the readings are far easier to read.
4. Probe once more to show that the cell reads like a healthy one again.

"Truths" are the 12 parameters of the cells being checked. They play the part of
the real hardware; nothing but their sensor readings is shown to an estimator.

Optionally each cell is first recorded while healthy (``commission``). Readings
are then judged by how far they moved from that record, which cancels much of
the difference between the cell and its simulation, and any steady sensor offset.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .health import N_ALL, N_BASE, PRIOR, Sensor, Twins

NORMAL_CHANNELS = (2, 8)     # Fz of the left and right pad: pressed along the pad face normal
GRIP_STIFFNESS = 8000.0      # change of grip force per metre of gap [N/m], measured in simulation
GRIP_STEP = 0.005            # largest correction per closing attempt [m]
GRIP_ATTEMPTS = 8


def compose(compensation, residual) -> np.ndarray:
    """The correction after adding an estimated remaining error to it."""
    turn = Rotation.from_rotvec(residual[3:6])
    return np.concatenate([residual[:3] + turn.apply(compensation[:3]),
                           (turn * Rotation.from_rotvec(compensation[3:6])).as_rotvec()])


def remaining(truth, compensation) -> np.ndarray:
    """Base error still present in a cell whose controller applies ``compensation``."""
    turn = Rotation.from_rotvec(truth[3:6]) * Rotation.from_rotvec(compensation[3:6]).inv()
    return np.concatenate([truth[:3] - turn.apply(compensation[:3]), turn.as_rotvec()])


class HealthCheck:
    def __init__(self, planner: Twins, sensor: Sensor, rng, cells: Twins = None):
        """``cells`` simulates the hardware; give a different model to test the
        estimators against physics they were not trained on."""
        self.planner, self.cells = planner, cells or planner
        self.sensor, self.rng = sensor, rng
        healthy = planner.run(np.zeros(N_ALL), [planner.grip_plan_for(np.zeros(N_BASE))])
        self.healthy_grip = float(np.abs(healthy.force_torque[0, 0, NORMAL_CHANNELS]).mean())
        self.healthy = planner.run(np.zeros(N_ALL)).force_torque[0]
        self.record = None      # healthy readings of each cell, if commissioned

    def commission(self, truths, repeats=10):
        """Record each cell before its bump, averaged over ``repeats`` checks.

        Same cell and same friction and stiffnesses; no base error, and the
        part placed anew.
        """
        healthy = truths.copy()
        healthy[:, :N_BASE] = 0.0
        healthy[:, 9:] = self.rng.normal(0.0, 1.0, (len(truths), N_ALL - 9)) * PRIOR[9:]
        readings = self.cells.run(healthy).force_torque
        noise = self.sensor.sigma(readings.shape[1]).reshape(readings.shape[1], 12) / np.sqrt(repeats)
        self.record = readings + self.rng.normal(0.0, 1.0, readings.shape) * noise

    def _noisy(self, readings):
        noise = self.sensor.sigma(readings.shape[-2]).reshape(readings.shape[-2], 12)
        return readings + self.rng.normal(0.0, 1.0, readings.shape) * noise

    def close_grip(self, truths) -> tuple:
        """(corrections along the grip axis, whether each reached the usual force)."""
        compensation = np.zeros((len(truths), N_BASE))
        if self.record is None:
            usual = np.full(len(truths), self.healthy_grip)
        else:
            usual = np.abs(self.record[:, 0, NORMAL_CHANNELS]).mean(axis=1)
        tolerance = max(4.0, 2.0 * self.sensor.force / np.sqrt(2.0))
        waiting = np.arange(len(truths))
        for _ in range(GRIP_ATTEMPTS):
            plans = [self.planner.grip_plan_for(c) for c in compensation[waiting]]
            readings = self._noisy(self.cells.run(truths[waiting], plans).force_torque)
            force = np.abs(readings[:, 0, NORMAL_CHANNELS]).mean(axis=1)
            error = usual[waiting] - force
            off = np.abs(error) > tolerance
            waiting, error = waiting[off], error[off]
            if not len(waiting):
                break
            compensation[waiting, 0] += np.clip(error / GRIP_STIFFNESS, -GRIP_STEP, GRIP_STEP)
        reached = np.ones(len(truths), dtype=bool)
        reached[waiting] = False
        return compensation, reached

    def probe(self, truths, compensations) -> tuple:
        """(noisy readings, part lifted) from one round of probing moves."""
        plans = [self.planner.plan_for(c) for c in compensations]
        result = self.cells.run(truths, plans)
        held = self.cells.checkpoints.index("held")
        lifted = result.part_height[:, held:].min(axis=1) > 0.02
        readings = self._noisy(result.force_torque)
        if self.record is not None:
            readings = readings - self.record + self.healthy
        return readings, lifted

    def run(self, truths, estimator, rounds=2, log=None) -> dict:
        say = log or (lambda text: None)
        compensation, reached = self.close_grip(truths)
        say(f"  grip closed: {reached.sum()} of {len(truths)} reached the usual force")
        history = [compensation.copy()]
        readings, lifted = None, []
        for number in range(1, rounds + 1):
            readings, up = self.probe(truths, compensation)
            lifted.append(up)
            estimate, std = estimator.predict(readings.reshape(len(truths), -1))
            compensation = np.array([compose(c, e) for c, e in zip(compensation, estimate)])
            history.append(compensation.copy())
            say(f"  round {number}: part lifted in {up.sum()} of {len(truths)}")
        _, up = self.probe(truths, compensation)
        lifted.append(up)
        say(f"  verification: part lifted in {up.sum()} of {len(truths)}")
        return {"compensation": history, "reached": reached, "lifted": lifted, "std": std}
