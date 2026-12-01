"""The two-pad cube grasp: targets, joint waypoints and their validity rules."""
from dataclasses import dataclass

import numpy as np
import yaml

from . import paths
from .collision import ClearanceChecker, is_pad_cube
from .description import ALL_JOINTS, ARM_JOINTS, ARMS, home_pose
from .kinematics import pad_rotation, solve_ik
from .srdf import disabled_collisions

# The left arm works from -X and the right arm from +X; each pad faces the cube.
SIDE = {"left": -1.0, "right": 1.0}

# Starting points that select the elbow and wrist branch found to be clear of
# every collision. The solver still computes each waypoint from its target.
IK_SEEDS = {
    "left": (-0.613278, -0.877973, 1.790967, -0.912995, 0.172120, 0.0),
    "right": (-2.528315, -2.263620, -1.790967, -2.228598, -0.172120, 0.0),
}

# Joint poses for the free-space demo Objectives (not part of the grasp).
DEMO_POSE = {
    "left": (-0.7816282522131406, -0.9, 1.2, -1.2, 0.3, 0.3),
    "right": (-2.3599644013766525, -2.0, -1.0, -1.0, -0.5, 0.5),
}

# Stage key -> waypoint name shown in MoveIt Pro. Every waypoint stores all
# twelve joints; a single-arm Objective uses only that arm's six.
WAYPOINT_NAMES = {
    "home": "Cell Home",
    "pre_grasp": "Grasp Standoff",
    "contact": "Grasp Contact",
    "lifted": "Grasp Lifted",
    "left_pre_grasp": "Left Reach Standoff",
    "left_near": "Left Reach Near",
    "independent": "Independent Reach",
    "left_demo": "Left Arm Reach",
}
STAGES = tuple(WAYPOINT_NAMES)

LINK_PADDING = 0.01  # MoveIt Pro's default padding on each link [m]


@dataclass(frozen=True)
class GraspSpec:
    pad_height: float = 0.02   # grasp point above the cube centre [m]
    standoff: float = 0.15     # pad face to cube face before closing [m]
    squeeze: float = 0.003     # commanded overlap of each pad into the cube [m]
    lift: float = 0.08         # [m]
    near: float = 0.005        # pad to cube gap for the single-arm reach [m]


@dataclass(frozen=True)
class Segment:
    """A straight joint-space move between two stages, and the rule it must meet."""
    start: str
    end: str
    padding: float      # link_padding the Objective asks MoveIt Pro to use
    clearance: float    # smallest distance allowed between any checked pair
    pads_may_touch: bool


def _free(start, end):
    return Segment(start, end, LINK_PADDING, 2 * LINK_PADDING, False)


# Every move an Objective makes (return moves retrace these). Free-space moves
# keep two paddings apart. Moves next to the object run with zero padding (the
# mounting plate sits 7 mm from the cube face there), and only the two grasp
# moves let a pad touch the cube.
SEGMENTS = (
    _free("home", "pre_grasp"),
    Segment("pre_grasp", "contact", 0.0, 0.005, True),
    Segment("contact", "lifted", 0.0, 0.005, True),
    _free("home", "left_pre_grasp"),
    Segment("left_pre_grasp", "left_near", 0.0, 0.004, False),
    _free("home", "independent"),
    _free("home", "left_demo"),
)


def pad_target(cube, spec: GraspSpec, arm: str, stage: str):
    """World pose of an arm's contact frame at a grasp stage."""
    gap = {"pre_grasp": spec.standoff, "near": spec.near}.get(stage, -spec.squeeze)
    up = spec.pad_height + (spec.lift if stage == "lifted" else 0.0)
    position = cube.rest_center + [SIDE[arm] * (cube.half + gap), 0.0, up]
    return position, pad_rotation([-SIDE[arm], 0.0, 0.0])


def solve_waypoints(cell, spec: GraspSpec = GraspSpec()) -> dict:
    """{stage: {arm: joint angles}}; raises if any target is unreachable."""
    home = home_pose()
    waypoints = {"home": home}
    seed = {arm: np.array(IK_SEEDS[arm]) for arm in ARMS}
    for stage in ("pre_grasp", "contact", "lifted", "near"):
        waypoints[stage] = {}
        for arm in ARMS:
            q = solve_ik(cell, arm, *pad_target(cell.cube, spec, arm, stage), seed[arm])
            if q is None:
                raise RuntimeError(f"no inverse kinematics solution: {arm} {stage}")
            waypoints[stage][arm] = q
            if stage != "near":
                seed[arm] = q
    near = waypoints.pop("near")
    waypoints["left_pre_grasp"] = {"left": waypoints["pre_grasp"]["left"], "right": home["right"]}
    waypoints["left_near"] = {"left": near["left"], "right": home["right"]}
    waypoints["independent"] = {arm: np.array(DEMO_POSE[arm]) for arm in ARMS}
    waypoints["left_demo"] = {"left": np.array(DEMO_POSE["left"]), "right": home["right"]}
    return waypoints


def planner_checker(cell) -> ClearanceChecker:
    """Checks the pairs MoveIt checks, plus pad and cube (ruled on per segment)."""
    ignored = {pair for pair, reason in disabled_collisions().items() if reason != "Grasp"}
    return ClearanceChecker(cell, ignore=ignored)


def check_segment(checker, waypoints, segment: Segment, spec: GraspSpec = GraspSpec(),
                  cube_follows=True, joint_step=0.01) -> list:
    """Sample a segment and return its violations as (fraction, pair, distance).

    ``cube_follows`` moves the cube with the pads during the lift, as in
    physics; with False it stays on the table, as in MoveIt's planning scene.
    """
    start, end = waypoints[segment.start], waypoints[segment.end]
    span = max(np.abs(end[a] - start[a]).max() for a in ARMS)
    count = max(2, int(np.ceil(span / joint_step)) + 1)
    rest = checker.cell.cube.rest_center
    violations = []
    for s in np.linspace(0.0, 1.0, count):
        q = {a: start[a] + s * (end[a] - start[a]) for a in ARMS}
        lift = s * spec.lift if (cube_follows and segment.end == "lifted") else 0.0
        found = checker.distances(q, rest + [0.0, 0.0, lift], cutoff=segment.clearance)
        for pair, distance in found.items():
            if not (segment.pads_may_touch and is_pad_cube(pair)):
                violations.append((float(s), tuple(sorted(pair)), float(distance)))
    return violations


def write_waypoints(waypoints: dict, path=paths.WAYPOINTS):
    """Save the stages in MoveIt Pro's waypoint file format."""
    def stamp():  # a fresh dict each time, so the YAML has no aliases
        return {"frame_id": "", "stamp": {"sec": 0, "nanosec": 0}}

    entries = []
    for stage in STAGES:
        values = [round(float(v), 9) for arm in ARMS for v in waypoints[stage][arm]]
        entries.append({
            "name": WAYPOINT_NAMES[stage],
            "description": "Generated by tools/generate_waypoints.py",
            "favorite": False,
            "joint_group_names": ["dual_arm", "left_arm", "right_arm"],
            "joint_state": {"header": stamp(), "name": list(ALL_JOINTS), "position": values,
                            "velocity": [], "effort": []},
            "multi_dof_joint_state": {"header": stamp(), "joint_names": [], "transforms": [],
                                      "twist": [], "wrench": []},
        })
    path.write_text(yaml.safe_dump(entries, sort_keys=False))


def read_waypoints(path=paths.WAYPOINTS) -> dict:
    """{stage: {arm: joint angles}} exactly as MoveIt Pro will load them."""
    by_name = {entry["name"]: entry["joint_state"] for entry in yaml.safe_load(path.read_text())}
    out = {}
    for stage in STAGES:
        state = by_name[WAYPOINT_NAMES[stage]]
        values = dict(zip(state["name"], state["position"]))
        out[stage] = {arm: np.array([values[j] for j in ARM_JOINTS[arm]]) for arm in ARMS}
    return out
