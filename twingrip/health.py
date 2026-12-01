"""Grip Health Check: find how far one arm has been moved, from wrist forces.

The cell grasps a reference part with its usual joint commands, probes it with
small moves and records the force and torque at each pad. A "twin" (the same
simulation with a guessed base error) predicts those readings; the guess is
refined until prediction and measurement agree.

The 12 parameters of a twin are the base error being looked for (6) followed by
things the check does not know exactly and must not mistake for a base error (6).
"""
import copy
import os
from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout
from scipy.spatial.transform import Rotation, Slerp

from .cell import Cell
from .description import ARMS
from .grasp import SIDE, GraspSpec, solve_waypoints
from .kinematics import pad_rotation, solve_ik_near
from .sim import quintic

SQUEEZE = 0.003          # commanded overlap of each pad into the part [m]
PROBE_SQUEEZE = 0.005    # second grip level, which reveals the grip stiffness
LIFT = 0.05              # height at which the part is probed [m]
WINDOW = 0.1             # readings are averaged over this long at each checkpoint [s]
VIA = 4                  # pieces each probing move is split into, to keep the grip steady

# name, object shift [m], object rotation about world X, Y, Z [deg]
PROBES = (
    ("shift +y", (0.0, 0.04, 0.0), (0, 0, 0)),
    ("shift -y", (0.0, -0.04, 0.0), (0, 0, 0)),
    ("shift +z", (0.0, 0.0, 0.04), (0, 0, 0)),
    ("roll +", (0, 0, 0), (10, 0, 0)),
    ("roll -", (0, 0, 0), (-10, 0, 0)),
    ("pitch +", (0, 0, 0), (0, 10, 0)),
    ("pitch -", (0, 0, 0), (0, -10, 0)),
    ("yaw +", (0, 0, 0), (0, 0, 10)),
    ("yaw -", (0, 0, 0), (0, 0, -10)),
)


@dataclass(frozen=True)
class Parameter:
    name: str
    unit: str
    to_unit: float   # multiply the SI value by this to get ``unit``
    prior: float     # standard deviation expected before measuring (SI)
    step: float      # finite-difference step (SI)


_MM, _DEG = 1000.0, 180.0 / np.pi
BASE_ERROR = tuple(
    [Parameter(f"shift {axis}", "mm", _MM, 0.005, 0.0004) for axis in "xyz"]
    + [Parameter(f"turn {axis}", "deg", _DEG, np.radians(0.7), np.radians(0.06)) for axis in "xyz"]
)
UNKNOWNS = (
    Parameter("pad friction", "mu", 1.0, 0.1, 0.02),
    Parameter("servo stiffness", "%", 100.0, 0.1, 0.02),
    Parameter("contact softness", "%", 100.0, 0.2, 0.04),
    Parameter("part position x", "mm", _MM, 0.003, 0.0005),
    Parameter("part position y", "mm", _MM, 0.003, 0.0005),
    Parameter("part yaw", "deg", _DEG, np.radians(1.0), np.radians(0.2)),
)
PARAMETERS = BASE_ERROR + UNKNOWNS
N_BASE, N_ALL = len(BASE_ERROR), len(PARAMETERS)
PRIOR = np.array([p.prior for p in PARAMETERS])


@dataclass(frozen=True)
class Step:
    label: str
    command: dict        # {arm: six joint angles}
    move: float          # [s]
    hold: float          # [s]
    measure: bool = True
    via: tuple = ()      # joint commands passed through on the way to ``command``


def probe_plan(cell, probes=PROBES) -> tuple:
    """(start commands, steps): the joint commands the healthy cell would send."""
    waypoints = solve_waypoints(cell, GraspSpec(squeeze=SQUEEZE, lift=LIFT))
    center = cell.cube.rest_center + [0.0, 0.0, GraspSpec().pad_height + LIFT]
    ready = waypoints["lifted"]

    def pose_command(shift=(0.0, 0.0, 0.0), rotation=Rotation.identity(), squeeze=SQUEEZE, seed=ready):
        """Joint commands holding the part shifted and turned from the probing pose."""
        command = {}
        for arm in ARMS:
            offset = np.array([SIDE[arm] * (cell.cube.half - squeeze), 0.0, 0.0])
            position = center + np.asarray(shift) + rotation.apply(offset)
            q = solve_ik_near(cell, arm, position, rotation * pad_rotation([-SIDE[arm], 0, 0]), seed[arm])
            if q is None:
                raise RuntimeError(f"probe pose out of reach for the {arm} arm: {shift}")
            command[arm] = q
        return command

    def path_step(name, previous, target, move, hold, measure=True):
        """A step whose joint path follows the part moving rigidly between two poses."""
        (shift_a, turn_a), (shift_b, turn_b) = previous, target
        turns = Slerp([0.0, 1.0], Rotation.concatenate([turn_a, turn_b]))
        poses, seed = [], ready
        for fraction in np.arange(1, VIA + 1) / VIA:
            shift = (1 - fraction) * np.asarray(shift_a) + fraction * np.asarray(shift_b)
            seed = pose_command(shift, turns([fraction])[0], seed=seed)
            poses.append(seed)
        return Step(name, poses[-1], move, hold, measure, tuple(poses[:-1]))

    steps = [
        Step("on table", waypoints["contact"], 0.8, 0.4),
        Step("held", ready, 0.8, 0.6),
        Step("squeezed", pose_command(squeeze=PROBE_SQUEEZE), 0.4, 0.4),
        Step("release squeeze", ready, 0.4, 0.2, measure=False),
    ]
    neutral = ((0.0, 0.0, 0.0), Rotation.identity())
    previous = neutral
    for name, shift, turn in probes:
        target = (shift, Rotation.from_euler("xyz", turn, degrees=True))
        steps.append(path_step(name, previous, target, 0.6, 0.4))
        previous = target
    steps.append(path_step("return", previous, neutral, 0.5, 0.2, measure=False))
    return waypoints["pre_grasp"], tuple(steps)


@dataclass
class Readings:
    force_torque: np.ndarray   # (twins, checkpoints, 12): per arm Fx Fy Fz Tx Ty Tz
    part_height: np.ndarray    # (twins, checkpoints): rise of the part [m]
    unsteadiness: np.ndarray   # (twins, checkpoints, 12): spread inside the window


class Twins:
    """Simulates many versions of the cell at once on all processor cores."""

    def __init__(self, arm="right", threads=None, pads="box", probes=PROBES, noslip=None):
        self.arm = arm
        self.cell = Cell(sensors=True, pads=pads)
        if noslip is not None:
            self.cell.model.opt.noslip_iterations = noslip
        self.probes = probes
        self.start, self.steps = probe_plan(self.cell, probes)
        self.checkpoints = tuple(s.label for s in self.steps if s.measure)
        self.control, self._windows = self._controls(self.start, self.steps)
        threads = threads or os.cpu_count()
        self._data = [mujoco.MjData(self.cell.model) for _ in range(threads)]

        model, cell = self.cell.model, self.cell
        nominal = cell.scratch({})
        self._base = cell.body(f"{arm}_base_link")
        parent = model.body_parentid[self._base]
        self._base_pose = cell.pose(self._base, nominal)
        self._parent_pose = cell.pose(parent, nominal)
        grip_bodies = [cell.cube_body, *cell.pad_body.values()]
        self._grip_geoms = np.flatnonzero(np.isin(model.geom_bodyid, grip_bodies))

    def _controls(self, start, steps):
        """Actuator commands for every time step, and each checkpoint's window."""
        model = self.cell.model
        dt = model.opt.timestep
        rows, windows = [], []
        current = start
        total = 0
        for step in steps:
            moving, holding = int(round(step.move / dt)), int(round(step.hold / dt))
            s = quintic(np.arange(1, moving + 1) / moving)[:, None]
            block = np.zeros((moving + holding, model.nu))
            for arm in ARMS:
                knots = np.array([current[arm], *(v[arm] for v in step.via), step.command[arm]])
                along = np.linspace(0.0, 1.0, len(knots))
                path = np.stack([np.interp(s[:, 0], along, knots[:, j]) for j in range(6)], axis=1)
                block[:moving, self.cell.act[arm]] = path
                block[moving:, self.cell.act[arm]] = step.command[arm]
            rows.append(block)
            total += len(block)
            if step.measure:
                windows.append(slice(total - int(round(WINDOW / dt)), total))
            current = step.command
        return np.vstack(rows), tuple(windows)

    # ------------------------------------------------------------ one variant
    def model_for(self, theta):
        """A copy of the model with the parameters ``theta`` applied."""
        theta = np.asarray(theta, dtype=float)
        shift, turn = theta[:3], Rotation.from_rotvec(theta[3:6])
        friction, stiffness, softness = theta[6:9]
        model = copy.copy(self.cell.model)

        position, rotation = self._base_pose
        parent_position, parent_rotation = self._parent_pose
        inverse = parent_rotation.inv()
        model.body_pos[self._base] = inverse.apply(position + shift - parent_position)
        model.body_quat[self._base] = (inverse * turn * rotation).as_quat()[[3, 0, 1, 2]]
        model.geom_friction[self._grip_geoms, 0] += friction
        model.actuator_gainprm[:, 0] *= 1.0 + stiffness
        model.actuator_biasprm[:, 1] *= 1.0 + stiffness
        model.geom_solref[self._grip_geoms, 0] *= 1.0 + softness
        mujoco.mj_setConst(model, mujoco.MjData(model))
        return model

    def initial_state(self, theta, start=None):
        cell = self.cell
        data = mujoco.MjData(cell.model)
        mujoco.mj_resetDataKeyframe(cell.model, data, 0)
        for arm, values in (start or self.start).items():
            data.qpos[cell.qadr[arm]] = values
        dx, dy, yaw = theta[9:12]
        a = cell.cube_qadr
        data.qpos[a:a + 2] += (dx, dy)
        data.qpos[a + 3:a + 7] = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]
        kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
        state = np.empty(mujoco.mj_stateSize(cell.model, kind))
        mujoco.mj_getState(cell.model, data, state, kind)
        return state

    # --------------------------------------------------------------- many
    def run(self, thetas, plans=None) -> Readings:
        """Probe the part once per row of ``thetas``.

        ``plans`` optionally gives each twin its own (start, steps) commands;
        all of them must share one timing.
        """
        thetas = np.atleast_2d(thetas)
        models = [self.model_for(t) for t in thetas]
        if plans is None:
            states = np.array([self.initial_state(t) for t in thetas])
            control, windows = self.control[None], self._windows
        else:
            states = np.array([self.initial_state(t, start) for t, (start, _) in zip(thetas, plans)])
            built = [self._controls(*plan) for plan in plans]
            control, windows = np.array([c for c, _ in built]), built[0][1]
        state, sensor = rollout.rollout(models, self._data, states, control)

        height_index = 1 + self.cell.cube_qadr + 2   # state = time, qpos, ...
        rest = self.cell.cube.rest_origin[2]
        return Readings(
            force_torque=np.stack([sensor[:, w].mean(axis=1) for w in windows], axis=1),
            part_height=np.stack([state[:, w, height_index].mean(axis=1) - rest for w in windows], axis=1),
            unsteadiness=np.stack([sensor[:, w].std(axis=1) for w in windows], axis=1),
        )

    # ---------------------------------------------------- correcting an arm
    def _planner(self, compensation):
        """The cell as its controller sees it after a correction of the base."""
        planner = copy.copy(self.cell)
        planner.model = self.model_for(np.concatenate([compensation, np.zeros(N_ALL - N_BASE)]))
        planner.data, planner._scratch = mujoco.MjData(planner.model), mujoco.MjData(planner.model)
        return planner

    def plan_for(self, compensation) -> tuple:
        """(start, steps) the cell sends if it believes the base has moved.

        ``compensation`` is a base error (shift, rotation vector). The inverse
        kinematics is solved again for a base displaced by that amount.
        """
        return probe_plan(self._planner(compensation), self.probes)

    def grip_plan_for(self, compensation) -> tuple:
        """Like ``plan_for``, but only closing on the part while it rests."""
        waypoints = solve_waypoints(self._planner(compensation), GraspSpec(squeeze=SQUEEZE, lift=LIFT))
        return waypoints["pre_grasp"], (Step("on table", waypoints["contact"], 0.8, 0.4),)

    def grip_gap(self, thetas) -> np.ndarray:
        """How far each base error opens the grip along world X [m]."""
        thetas = np.atleast_2d(thetas)
        pad, _ = self.cell.fk(self.arm, self.steps[0].command[self.arm])
        lever = pad - self._base_pose[0]
        return thetas[:, 0] + np.cross(thetas[:, 3:6], lever)[:, 0]

    def gripped_samples(self, rng, count) -> np.ndarray:
        """Random twins whose grip has been closed to about the usual force.

        This is the state the readings are taken in, after the guarded grip
        (see ``close_grip``). Half the base errors are drawn smaller than the
        prior, which is where the second and third rounds of the check work.
        """
        thetas = rng.normal(0.0, 1.0, (count, N_ALL)) * PRIOR
        thetas[:, :N_BASE] *= rng.choice([1.0, 0.3], size=(count, 1))
        gap = rng.normal(0.0, 1.0, count) * rng.choice([0.0003, 0.001, 0.002], size=count)
        thetas[:, 0] += gap - self.grip_gap(thetas)
        return thetas

    def jacobian(self, theta, plan=None):
        """(prediction, derivative) of the flattened readings at ``theta``."""
        steps = np.diag([p.step for p in PARAMETERS])
        batch = np.vstack([theta, theta + steps, theta - steps])
        plans = None if plan is None else [plan] * len(batch)
        y = self.run(batch, plans).force_torque.reshape(len(batch), -1)
        derivative = (y[1:N_ALL + 1] - y[N_ALL + 1:]).T / (2 * np.diag(steps))
        return y[0], derivative


@dataclass(frozen=True)
class Sensor:
    """Error left in each averaged reading after zeroing in free space (1 sigma)."""
    name: str
    force: float    # [N]
    torque: float   # [Nm]

    def sigma(self, checkpoints: int) -> np.ndarray:
        per_arm = [self.force] * 3 + [self.torque] * 3
        return np.tile(per_arm * 2, checkpoints)


# The first takes half of the +-5 N, +-0.2 Nm precision on UR's UR10e datasheet
# as one standard deviation. The other two are assumed add-on sensors.
SENSORS = (
    Sensor("UR10e built-in", 2.5, 0.1),
    Sensor("add-on, medium", 0.5, 0.02),
    Sensor("add-on, fine", 0.1, 0.005),
)


def posterior_std(jacobian, sigma, rows=None) -> np.ndarray:
    """Best achievable standard deviation of every parameter (linearised).

    Uncertainty about the nuisance unknowns is carried into the base error.
    """
    if rows is not None:
        jacobian, sigma = jacobian[rows], sigma[rows]
    weighted = jacobian / sigma[:, None]
    information = weighted.T @ weighted + np.diag(PRIOR**-2.0)
    return np.sqrt(np.diag(np.linalg.inv(information)))


@dataclass
class Estimate:
    theta: np.ndarray    # all 12 parameters
    std: np.ndarray
    misfit: float        # root mean square of (measured - predicted) / sigma
    iterations: int

    @property
    def base_error(self):
        return self.theta[:N_BASE]


def estimate(twins: Twins, measured, sensor: Sensor, iterations=12, plan=None, start=None) -> Estimate:
    """Least-squares fit of the twin to the measured readings.

    Levenberg-Marquardt on all 12 parameters, with the prior as a penalty.
    ``plan`` is the commands the readings were taken with, if not the standard
    ones, and ``start`` a first guess.
    """
    y = np.asarray(measured).reshape(-1)
    # A small floor keeps the fit from trusting the simulator beyond its smoothness.
    sigma = np.hypot(sensor.sigma(len(twins.checkpoints)), Sensor("floor", 0.02, 0.001).sigma(len(twins.checkpoints)))
    precision = np.diag(PRIOR**-2.0)

    def cost(theta, prediction):
        return float(np.sum(((y - prediction) / sigma) ** 2) + theta @ precision @ theta)

    theta = np.zeros(N_ALL) if start is None else np.asarray(start, dtype=float).copy()
    plans = None if plan is None else [plan]
    damping, used = 1e-2, 0
    prediction, jacobian = twins.jacobian(theta, plan)
    current = cost(theta, prediction)
    for used in range(1, iterations + 1):
        weighted = jacobian / sigma[:, None]
        hessian = weighted.T @ weighted + precision
        gradient = weighted.T @ ((y - prediction) / sigma) - precision @ theta
        step = np.linalg.solve(hessian + damping * np.diag(np.diag(hessian)), gradient)
        trial = np.clip(theta + step, -4 * PRIOR, 4 * PRIOR)
        trial_prediction = twins.run(trial, plans).force_torque.reshape(-1)
        trial_cost = cost(trial, trial_prediction)
        if trial_cost < current:
            improvement = current - trial_cost
            theta, current, damping = trial, trial_cost, max(damping / 5, 1e-6)
            prediction, jacobian = twins.jacobian(theta, plan)
            if improvement < 1e-3 * current:
                break
        else:
            damping *= 10
    weighted = jacobian / sigma[:, None]
    covariance = np.linalg.inv(weighted.T @ weighted + precision)
    misfit = float(np.sqrt(np.mean(((y - prediction) / sigma) ** 2)))
    return Estimate(theta, np.sqrt(np.diag(covariance)), misfit, used)
