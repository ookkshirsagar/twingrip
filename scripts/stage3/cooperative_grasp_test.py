#!/usr/bin/env python3
"""Stage 3: cooperative grasp in physics (PROJECT_SPEC.md sec. 9).

Plays the exact waypoints MoveIt Pro uses: approach, close both pads, lift,
hold, set down and release. Every contact is watched; anything touching other
than pad-cube and cube-table fails the stage.

    python3 scripts/stage3/cooperative_grasp_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from twingrip import paths  # noqa: E402
from twingrip.cell import FRICTION_MU, Cell  # noqa: E402
from twingrip.description import ARM_JOINTS, ARMS, joint_limits  # noqa: E402
from twingrip.grasp import GraspSpec, read_waypoints  # noqa: E402
from twingrip.results import save_results  # noqa: E402
from twingrip.sim import ContactMonitor, move_duration, pad_contacts, play, render  # noqa: E402

# (label, start stage, end stage, minimum duration [s])
PHASES = (
    ("approach", "home", "pre_grasp", 2.5),
    ("close", "pre_grasp", "contact", 1.5),
    ("hold_contact", "contact", "contact", 1.0),
    ("lift", "contact", "lifted", 2.0),
    ("hold_lifted", "lifted", "lifted", 3.0),
    ("lower", "lifted", "contact", 2.0),
    ("release", "contact", "pre_grasp", 1.5),
    ("return", "pre_grasp", "home", 2.5),
)


def run(cell=None, picture=None) -> dict:
    """Simulate the whole cycle and return metrics plus pass/fail checks."""
    cell = cell or Cell()
    cell.reset()
    spec = GraspSpec()
    waypoints = read_waypoints()
    monitor = ContactMonitor(cell)
    limits = joint_limits()
    rest_center = cell.cube_pose()[0]

    logs, durations = {}, {}
    worst_tracking, worst_speed_ratio = 0.0, 0.0
    for label, start, end, minimum in PHASES:
        durations[label] = move_duration(waypoints[start], waypoints[end], minimum)
        log = logs[label] = {"center": [], "tilt": [], "separation": [], "force": [], "ratio": []}
        for command in play(cell, waypoints[start], waypoints[end], durations[label]):
            monitor.update()
            center, rotation = cell.cube_pose()
            contacts = pad_contacts(cell)
            log["center"].append(center)
            log["tilt"].append(np.degrees(rotation.magnitude()))
            log["separation"].append(np.linalg.norm(cell.pad_pose("left")[0] - cell.pad_pose("right")[0]))
            log["force"].append([contacts[a]["normal_force"] for a in ARMS])
            log["ratio"].append([contacts[a]["friction_ratio"] for a in ARMS])
            for arm in ARMS:
                worst_tracking = max(worst_tracking, float(np.abs(cell.q(arm) - command[arm]).max()))
                speed = np.array([limits[j]["max_velocity"] for j in ARM_JOINTS[arm]])
                worst_speed_ratio = max(worst_speed_ratio, float((np.abs(cell.qvel(arm)) / speed).max()))
        if label == "hold_lifted" and picture:
            render(cell, picture)

    # Statistics over the settled second half of the lifted hold.
    hold = {k: np.array(v)[len(v) // 2:] for k, v in logs["hold_lifted"].items()}
    lifted_height = float(hold["center"][:, 2].mean() - rest_center[2])
    force = hold["force"]
    ratio = float(hold["ratio"].max())
    placed_error = float(np.linalg.norm(logs["return"]["center"][-1] - rest_center))
    weight = cell.cube.mass * -cell.model.opt.gravity[2]

    metrics = {
        "lift_height_mm": lifted_height * 1000,
        "lift_target_mm": spec.lift * 1000,
        "max_cube_tilt_deg": float(hold["tilt"].max()),
        "pad_separation_std_mm": float(hold["separation"].std() * 1000),
        "normal_force_N": {a: {"mean": float(force[:, i].mean()), "min": float(force[:, i].min())}
                           for i, a in enumerate(ARMS)},
        "minimum_force_to_hold_per_pad_N": weight / (2 * FRICTION_MU),
        "max_friction_ratio": ratio,
        "friction_mu": FRICTION_MU,
        "placement_error_mm": placed_error * 1000,
        "max_tracking_error_deg": float(np.degrees(worst_tracking)),
        "max_speed_fraction_of_limit": worst_speed_ratio,
        "phase_durations_s": durations,
    }
    checks = {
        "no_forbidden_contact": monitor.clean,
        "reached_lift_height": abs(lifted_height - spec.lift) < 0.01,
        "cube_stayed_upright": metrics["max_cube_tilt_deg"] < 5.0,
        "pads_stayed_coordinated": metrics["pad_separation_std_mm"] < 2.0,
        "both_pads_loaded": bool(force.min() > 0.0),
        "inside_friction_cone": ratio < 0.95 * FRICTION_MU,
        "placed_back": placed_error < 0.01,
        "within_velocity_limits": worst_speed_ratio <= 1.0,
    }
    return {"overall_pass": all(checks.values()), "checks": checks, "metrics": metrics,
            "contacts": monitor.report()}


def main():
    picture = paths.RESULTS / "stage3" / "cooperative_grasp_lifted.png"
    picture.parent.mkdir(parents=True, exist_ok=True)
    result = run(picture=picture)
    for name, passed in result["checks"].items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    for name, value in result["metrics"].items():
        print(f"    {name}: {value}")
    print(f"    contacts: {result['contacts']}")
    save_results("stage3", "cooperative_grasp_test", result)
    sys.exit(0 if result["overall_pass"] else 1)


if __name__ == "__main__":
    main()
