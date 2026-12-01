#!/usr/bin/env python3
"""Stage 4: baseline cooperative controller (PROJECT_SPEC.md sec. 10).

Grasp the cube with the MoveIt Pro waypoints, hold it 5 cm up, then let a
closed-loop controller (twingrip/control.py) move it. Five experiments, each
restarted from the same ready state: lift, translation, rotation, combined and
placement. These numbers are what later methods are compared against.

    python3 scripts/stage4/baseline_controller_test.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from twingrip import paths  # noqa: E402
from twingrip.cell import FRICTION_MU, Cell  # noqa: E402
from twingrip.control import RigidGraspController  # noqa: E402
from twingrip.description import ARMS  # noqa: E402
from twingrip.grasp import GraspSpec, read_waypoints, solve_waypoints  # noqa: E402
from twingrip.results import save_results  # noqa: E402
from twingrip.sim import ContactMonitor, move_duration, pad_contacts, play, quintic, render  # noqa: E402

READY_LIFT = 0.05        # [m]
DURATION = 4.0           # per experiment [s]
SETTLE_FRACTION = 0.5    # the target is reached before this final share of it

# name, object translation [m], rotation about world Z [deg]
EXPERIMENTS = (
    ("lift", (0.0, 0.0, 0.08), 0.0),
    ("translation", (0.0, 0.12, 0.0), 0.0),
    ("rotation", (0.0, 0.0, 0.0), 25.0),
    ("combined", (0.0, 0.08, 0.0), 15.0),
    ("placement", (0.0, 0.15, -0.03), 0.0),
)


def establish_grasp(cell, monitor):
    """Drive from home to the cube held READY_LIFT above the table."""
    cell.reset()
    waypoints = read_waypoints()
    waypoints["ready"] = solve_waypoints(cell, GraspSpec(lift=READY_LIFT))["lifted"]
    for start, end, minimum in (
        ("home", "pre_grasp", 2.5), ("pre_grasp", "contact", 1.5), ("contact", "contact", 1.0),
        ("contact", "ready", 1.5), ("ready", "ready", 1.0),
    ):
        duration = move_duration(waypoints[start], waypoints[end], minimum)
        for _ in play(cell, waypoints[start], waypoints[end], duration):
            monitor.update()


def run_experiment(cell, controller, name, translation, yaw_deg) -> dict:
    monitor = ContactMonitor(cell)
    controller.capture()
    start_position, start_rotation = cell.cube_pose()
    goal_position = start_position + translation
    steps = int(round(DURATION / cell.model.opt.timestep))
    move_steps = int(round(steps * (1 - SETTLE_FRACTION)))

    position_error, angle_error = [], []
    force, ratio, drift, speed = [], [], [], []
    for step in range(steps):
        s = quintic((step + 1) / move_steps)
        position = start_position + s * (goal_position - start_position)
        rotation = Rotation.from_euler("z", s * yaw_deg, degrees=True) * start_rotation
        controller.step(position, rotation)
        monitor.update()

        center, orientation = cell.cube_pose()
        contacts = pad_contacts(cell)
        position_error.append(np.linalg.norm(position - center))
        angle_error.append(np.degrees((rotation * orientation.inv()).magnitude()))
        force.append([contacts[a]["normal_force"] for a in ARMS])
        ratio.append([contacts[a]["friction_ratio"] for a in ARMS])
        # How far each pad has moved relative to the object since hand-over.
        drift.append([np.linalg.norm(orientation.inv().apply(cell.pad_pose(a)[0] - center)
                                     - controller.offsets[a][0]) for a in ARMS])
        speed.append(np.concatenate([cell.qvel(a) for a in ARMS]))

    force, ratio, drift = np.array(force), np.array(ratio), np.array(drift)
    settled = slice(move_steps, None)
    metrics = {
        "final_position_error_mm": float(position_error[-1] * 1000),
        "max_position_error_mm": float(np.max(position_error) * 1000),
        "final_orientation_error_deg": float(angle_error[-1]),
        "max_orientation_error_deg": float(np.max(angle_error)),
        "max_grasp_drift_mm": float(drift.max() * 1000),
        "settled_friction_ratio": float(ratio[settled].max()),
        "peak_friction_ratio": float(ratio.max()),
        "mean_normal_force_N": {a: float(force[:, i].mean()) for i, a in enumerate(ARMS)},
        "min_normal_force_N": float(force.min()),
        "rms_joint_speed_deg_s": float(np.degrees(np.sqrt(np.mean(np.square(speed))))),
        "max_joint_speed_deg_s": float(np.degrees(np.max(np.abs(speed)))),
    }
    checks = {
        "no_forbidden_contact": monitor.clean,
        "reached_position": metrics["final_position_error_mm"] < 15.0,
        "reached_orientation": metrics["final_orientation_error_deg"] < 5.0,
        "both_pads_always_loaded": metrics["min_normal_force_N"] > 0.0,
        "inside_friction_cone": metrics["settled_friction_ratio"] < 0.95 * FRICTION_MU,
        "grasp_did_not_drift": metrics["max_grasp_drift_mm"] < 10.0,
    }
    return {"name": name, "translation_m": translation, "yaw_deg": yaw_deg,
            "success": all(checks.values()), "checks": checks, "metrics": metrics,
            "contacts": monitor.report()}


def run(cell=None, picture=None) -> dict:
    cell = cell or Cell()
    grasp_monitor = ContactMonitor(cell)
    establish_grasp(cell, grasp_monitor)
    ready_state = cell.save_state()
    controller = RigidGraspController(cell)

    experiments = []
    for name, translation, yaw_deg in EXPERIMENTS:
        cell.load_state(ready_state)
        experiments.append(run_experiment(cell, controller, name, np.array(translation), yaw_deg))
        if name == "combined" and picture:
            render(cell, picture, elevation=-20.0)

    return {
        "overall_pass": grasp_monitor.clean and all(e["success"] for e in experiments),
        "controller": {"gain": controller.gain, "max_linear_m_s": controller.max_linear,
                       "max_angular_rad_s": controller.max_angular, "damping": controller.damping},
        "grasp_contacts": grasp_monitor.report(),
        "experiments": experiments,
    }


def main():
    picture = paths.RESULTS / "stage4" / "baseline_controller_combined.png"
    picture.parent.mkdir(parents=True, exist_ok=True)
    result = run(picture=picture)
    for experiment in result["experiments"]:
        m = experiment["metrics"]
        failed = [name for name, passed in experiment["checks"].items() if not passed]
        print(f"{'PASS' if experiment['success'] else 'FAIL'}  {experiment['name']:<12}"
              f" error {m['final_position_error_mm']:.2f} mm / {m['final_orientation_error_deg']:.2f} deg,"
              f" drift {m['max_grasp_drift_mm']:.2f} mm, force >= {m['min_normal_force_N']:.1f} N,"
              f" friction {m['settled_friction_ratio']:.3f}"
              + (f"  failed: {failed} {experiment['contacts']['violations_mm']}" if failed else ""))
    print(f"grasp phase contacts: {result['grasp_contacts']}")
    save_results("stage4", "baseline_controller_test", result)
    sys.exit(0 if result["overall_pass"] else 1)


if __name__ == "__main__":
    main()
