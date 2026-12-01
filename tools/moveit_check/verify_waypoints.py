#!/usr/bin/env python3
"""Confirm the grasp moves with MoveIt's own collision engine (needs Docker).

    python3 tools/moveit_check/verify_waypoints.py

Every sampled state of every segment must be collision-free at the link padding
its Objective requests. In the simulator config MoveIt sees the cube move, so
setting it down is checked as MoveIt checks it: against the cube where it hangs
before the move starts. A known-bad grasp (pads facing away from the cube) is
checked too and must be reported, proving the checker can see a collision.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as moveit_check  # noqa: E402
from twingrip.description import ALL_JOINTS, ARMS  # noqa: E402
from twingrip.grasp import LINK_PADDING, SEGMENTS, GraspSpec, Segment, read_waypoints  # noqa: E402
from twingrip.results import save_results  # noqa: E402

CUBE = ["cube_joint/" + name for name in
        ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z", "rot_w")]
# Heights [m] of the cube before the set-down move: as commanded, and sagged.
SET_DOWN_CUBE = {"set_down": GraspSpec().lift, "set_down_sagged": GraspSpec().lift - 0.005}

# The grasp this project used before 2026-12-01.
KNOWN_BAD = [-0.148406, -0.675499, 1.097239, -0.421740, -2.504600, 0.0,
             -2.993187, -2.466094, -1.097239, -2.719853, 2.504600, 0.0]


def main():
    waypoints = read_waypoints()
    lines = ["JOINTS " + " ".join([*ALL_JOINTS, *CUBE])]
    rules = {}

    def add(label, values, padding, cube_height=0.0):
        rules[label] = padding
        cube = [0.0, 0.0, cube_height, 0.0, 0.0, 0.0, 1.0]
        lines.append(f"STATE {label} " + " ".join(f"{v:.9f}" for v in [*values, *cube]))

    def add_move(name, segment, cube_height=0.0):
        start, end = waypoints[segment.start], waypoints[segment.end]
        span = max(np.abs(end[a] - start[a]).max() for a in ARMS)
        count = int(np.ceil(span / 0.005)) + 1
        for i, s in enumerate(np.linspace(0.0, 1.0, count)):
            q = np.concatenate([start[a] + s * (end[a] - start[a]) for a in ARMS])
            add(f"{name}#{i}", q, segment.padding, cube_height)

    for segment in SEGMENTS:
        add_move(f"{segment.start}>{segment.end}", segment)
    for name, height in SET_DOWN_CUBE.items():
        add_move(name, Segment("lifted", "contact", 0.0, 0.005, True), height)
    add("known_bad", KNOWN_BAD, 0.0)

    report = moveit_check.run("check", "", states="\n".join(lines) + "\n")
    summary, control = {}, []
    for state in report["states"]:
        padding = rules[state["label"]]
        if padding not in (0.0, LINK_PADDING):
            raise ValueError(f"the checker has no {padding} m padding result")
        found = state["padded" if padding else "unpadded"]
        if state["label"] == "known_bad":
            control = found
            continue
        name = state["label"].split("#")[0]
        entry = summary.setdefault(name, {"link_padding_m": padding, "states": 0,
                                          "states_in_collision": 0, "pairs": [],
                                          "pairs_at_default_padding": [],
                                          "out_of_joint_limits": 0})
        entry["states"] += 1
        # Informational: what the default 1 cm padding would have reported.
        for a, b, _ in state["padded"]:
            if [a, b] not in entry["pairs_at_default_padding"]:
                entry["pairs_at_default_padding"].append([a, b])
        entry["states_in_collision"] += bool(found)
        entry["out_of_joint_limits"] += not state["in_bounds"]
        for a, b, _ in found:
            if [a, b] not in entry["pairs"]:
                entry["pairs"].append([a, b])

    for name, entry in summary.items():
        print(f"{name:24s} padding {entry['link_padding_m']:.3f} m: {entry['states']:4d} states, "
              f"{entry['states_in_collision']} in collision {entry['pairs'] or ''}")
        if entry["pairs_at_default_padding"] and not entry["link_padding_m"]:
            print(f"{'':24s} (at 1 cm padding it would report {entry['pairs_at_default_padding']})")
    print(f"known-bad grasp: {len(control)} colliding pairs reported (must be > 0)")

    passed = bool(control) and all(
        e["states_in_collision"] == 0 and e["out_of_joint_limits"] == 0 for e in summary.values())
    save_results("moveit_check", "waypoint_check", {
        "overall_pass": passed,
        "engine": "MoveIt PlanningScene self-collision (FCL); cube on the table, "
                  "except in the set-down moves where it starts lifted",
        "links_with_geometry": report["links_with_geometry"],
        "segments": summary,
        "known_bad_grasp_colliding_pairs": [[a, b, d] for a, b, d in control],
    })
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
