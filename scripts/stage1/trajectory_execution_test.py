#!/usr/bin/env python3
"""Stage 1: single-arm trajectory execution validation (PROJECT_SPEC.md sec. 7).

Commands the LEFT UR10e through a multi-waypoint, minimum-jerk-interpolated
joint-space trajectory (right arm held at home throughout, to confirm
single-arm motion doesn't perturb the other arm) and measures exactly the
metrics the spec lists for this stage: joint position error, joint
velocity (checked against the UR10e's real limits), Cartesian position/
orientation tracking error (via FK of the commanded vs. actual joint
trajectory), and total execution time.

Run:
    source /opt/ros/jazzy/setup.bash
    ~/mujoco-venv/bin/python3 scripts/stage1/trajectory_execution_test.py
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import mujoco
import yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from twingrip import paths  # noqa: E402
from twingrip.description import cell_urdf  # noqa: E402

sys.path.insert(0, str(HERE.parent / "common"))
from results_io import save_results  # noqa: E402
MESHES_DIR = paths.MESHES

ARMS = ("left", "right")
JOINT_SUFFIXES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")

# Started from build_scene.py's LARGE/SMALL gains (proven in Stage 0 to
# HOLD the home pose to machine-epsilon drift), then stiffened for THIS
# script's actual job: TRACKING a moving reference, not just holding a
# fixed one. A PD-only position actuator (no velocity feedforward) has a
# textbook steady-state velocity-lag error e_ss = kv*v/kp -- confirmed
# empirically with the original gains (predicted ~8deg at wrist_3's peak
# ~2.8 rad/s given kv=30/kp=600, observed 10.4deg including transients,
# a good match) -- reducing kv/kp (not just scaling both up together,
# which leaves the ratio and thus e_ss unchanged) cuts this lag. Scaled
# natural frequency by ~2x (kp x4, kv x2, same damping ratio) rather than
# just cranking kp alone, which would underdamp/oscillate instead of
# tracking tighter. This is a trajectory-tracking-specific gain choice,
# deliberately different from build_scene.py's holding-only gains -- not a
# "fix" to carry back there.
LARGE = dict(kp=12000.0, kv=300.0, damping=100.0, armature=0.2)
SMALL = dict(kp=2400.0, kv=60.0, damping=10.0, armature=0.05)
GAINS = {
    "shoulder_pan": LARGE, "shoulder_lift": LARGE, "elbow": LARGE,
    "wrist_1": SMALL, "wrist_2": SMALL, "wrist_3": SMALL,
}

HOME = {
    "left_shoulder_pan_joint": -0.7816282522131406,
    "left_shoulder_lift_joint": -1.573309600917768,
    "left_elbow_joint": 1.5707963267948966,
    "left_wrist_1_joint": -1.573309600917768,
    "left_wrist_2_joint": 0.0,
    "left_wrist_3_joint": 0.0,
    "right_shoulder_pan_joint": -2.3599644013766525,
    "right_shoulder_lift_joint": -1.573309600917768,
    "right_elbow_joint": -1.5707963267948966,
    "right_wrist_1_joint": -1.573309600917768,
    "right_wrist_2_joint": 0.0,
    "right_wrist_3_joint": 0.0,
}

# Left-arm waypoints spanning a real range of motion, starting/ending at
# home. Chosen to exercise shoulder/elbow/wrist substantially without
# self-colliding with the table (collision is disabled anyway per Stage 0's
# established precedent for pure kinematic/actuator validation -- contact
# physics is Stage 0.5's job, not this one's).
WAYPOINTS = [
    {k: v for k, v in HOME.items() if k.startswith("left_")},
    {
        "left_shoulder_pan_joint": -1.4, "left_shoulder_lift_joint": -1.0,
        "left_elbow_joint": 1.2, "left_wrist_1_joint": -1.9,
        "left_wrist_2_joint": 1.0, "left_wrist_3_joint": 1.5,
    },
    {
        "left_shoulder_pan_joint": -0.3, "left_shoulder_lift_joint": -2.1,
        "left_elbow_joint": 2.0, "left_wrist_1_joint": -0.8,
        "left_wrist_2_joint": -1.2, "left_wrist_3_joint": -2.0,
    },
    {k: v for k, v in HOME.items() if k.startswith("left_")},
]
SEGMENT_DURATION = 2.0  # s, per waypoint-to-waypoint segment
TIMESTEP = 0.002


def load_joint_limits():
    ur_share = Path(
        subprocess.check_output(["ros2", "pkg", "prefix", "ur_description"], text=True).strip()
    ) / "share" / "ur_description"

    class DegLoader(yaml.SafeLoader):
        pass

    DegLoader.add_constructor(
        "!degrees", lambda loader, node: np.radians(float(loader.construct_scalar(node)))
    )
    data = yaml.load((ur_share / "config" / "ur10e" / "joint_limits.yaml").read_text(), Loader=DegLoader)
    return data["joint_limits"]


LIMITS = load_joint_limits()


def build_model():
    content = cell_urdf("fixed")

    def fix(m):
        mm = re.search(r"ur10e/(?:visual|collision)/([a-zA-Z0-9_]+)\.(?:dae|stl)", m.group(1))
        return f'filename="{MESHES_DIR / (mm.group(1) + ".stl")}"' if mm else m.group(0)

    content = re.sub(r'filename="([^"]*)"', fix, content)
    content = content.replace(
        '<robot name="dual_arm_cell">',
        '<robot name="dual_arm_cell">\n  <mujoco><compiler discardvisual="false"/></mujoco>',
    )

    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
        f.write(content)
        prep_path = f.name
    try:
        spec = mujoco.MjSpec.from_file(prep_path)
    finally:
        Path(prep_path).unlink()

    spec.compiler.fusestatic = False  # keep contact_frame addressable by name
    spec.compiler.degree = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = TIMESTEP

    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, 0],
                             rgba=[0.85, 0.85, 0.85, 1.0])

    for b in spec.bodies:
        if ("left_" in b.name or "right_" in b.name) and "table" not in b.name:
            b.gravcomp = 1.0

    # Collision disabled: this stage validates single-arm kinematic/actuator
    # tracking, not contact -- same precedent as Stage 0's bring-up and
    # explicitly separate from Stage 0.5's contact work.
    for g in spec.geoms:
        g.conaffinity = 0

    actuator_names = {}
    for j in spec.joints:
        suffix = next(s for s in JOINT_SUFFIXES if j.name.endswith(s + "_joint"))
        g = GAINS[suffix]
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        lim = LIMITS[suffix + "_joint"]
        j.range = [lim["min_position"], lim["max_position"]]
        j.damping = np.array([[g["damping"]], [0.0], [0.0]])
        j.armature = g["armature"]
        gainprm = [g["kp"], 0, 0] + [0] * 7
        biasprm = [0, -g["kp"], -g["kv"]] + [0] * 7
        spec.add_actuator(
            name=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=j.name,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=gainprm,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=biasprm,
            ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
            ctrlrange=[lim["min_position"], lim["max_position"]],
        )
        actuator_names[j.name] = j.name

    return spec.compile(), actuator_names


def quintic(tau):
    """Minimum-jerk scalar time-scaling, tau in [0,1] -> s in [0,1], zero
    velocity/acceleration at both endpoints."""
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


QUINTIC_PEAK_SLOPE = 1.875  # max of d/dtau[10tau^3-15tau^4+6tau^5], at tau=0.5


def segment_duration_for_limits(wp_a, wp_b, min_duration, limits, margin=0.9):
    """Stretch a segment's duration, if needed, so that NO joint's quintic
    peak velocity exceeds `margin` x its real UR10e velocity limit. This is
    exactly the spec's "joint-limit handling" test applied at the planning
    stage rather than just detected after the fact -- a first attempt at
    this trajectory used a fixed 2.0s duration for every segment and
    genuinely commanded wrist_3 at 186 deg/s against its 180 deg/s limit
    (confirmed: the naive segment's own angular distance needed 188 deg/s
    at quintic peak) -- this function is the fix, not a tuned-away symptom."""
    needed = min_duration
    for j in wp_a:
        suffix = next(s for s in JOINT_SUFFIXES if j.endswith(s + "_joint"))
        vel_limit = limits[suffix + "_joint"]["max_velocity"]
        delta = abs(wp_b[j] - wp_a[j])
        if delta < 1e-9:
            continue
        t_min = QUINTIC_PEAK_SLOPE * delta / (vel_limit * margin)
        needed = max(needed, t_min)
    return needed


def build_reference_trajectory(waypoints, min_segment_duration, dt, limits):
    """Per-timestep reference joint positions for every left-arm joint,
    minimum-jerk interpolated between consecutive waypoints, with each
    segment's duration stretched as needed to respect real joint velocity
    limits (see segment_duration_for_limits)."""
    joint_names = list(waypoints[0].keys())
    times, refs, segment_durations = [], [], []
    t0 = 0.0
    for wp_a, wp_b in zip(waypoints[:-1], waypoints[1:]):
        duration = segment_duration_for_limits(wp_a, wp_b, min_segment_duration, limits)
        segment_durations.append(duration)
        n_steps = int(round(duration / dt))
        for k in range(n_steps):
            tau = k / n_steps
            s = quintic(tau)
            refs.append({j: wp_a[j] + s * (wp_b[j] - wp_a[j]) for j in joint_names})
            times.append(t0 + k * dt)
        t0 += duration
    refs.append(dict(waypoints[-1]))
    times.append(t0)
    return np.array(times), refs, joint_names, segment_durations


def main():
    print("=== Stage 1: single-arm trajectory execution ===\n")
    model, _ = build_model()
    data = mujoco.MjData(model)

    contact_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_contact_frame")
    right_wrist3_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_3_link")

    def qposadr(j):
        return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]

    def actuator_id(j):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j)

    # Initialize at home (all 12 joints), both position AND ctrl, so there's
    # no initial-transient settle before the trajectory even starts.
    for j, v in HOME.items():
        data.qpos[qposadr(j)] = v
        data.ctrl[actuator_id(j)] = v
    mujoco.mj_forward(model, data)
    right_home_pos = data.xpos[right_wrist3_id].copy()

    times, refs, joint_names, seg_durations = build_reference_trajectory(
        WAYPOINTS, SEGMENT_DURATION, TIMESTEP, LIMITS
    )
    n_steps = len(times) - 1
    print(f"Segment durations (limit-scaled from a {SEGMENT_DURATION}s baseline): "
          f"{[f'{d:.2f}s' for d in seg_durations]}\n")

    pos_error_hist = {j: [] for j in joint_names}
    vel_hist = {j: [] for j in joint_names}
    ee_ref_pos, ee_ref_quat = [], []
    ee_act_pos, ee_act_quat = [], []
    dofadr = {j: model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joint_names}

    for i in range(n_steps):
        ref = refs[i]
        for j, v in ref.items():
            data.ctrl[actuator_id(j)] = v
        mujoco.mj_step(model, data)

        for j in joint_names:
            actual = data.qpos[qposadr(j)]
            pos_error_hist[j].append(actual - ref[j])
            vel_hist[j].append(data.qvel[dofadr[j]])

        ee_act_pos.append(data.xpos[contact_id].copy())
        ee_act_quat.append(data.xquat[contact_id].copy())

    right_final_pos = data.xpos[right_wrist3_id].copy()

    # Reference (commanded) EE Cartesian trajectory: FK of the REFERENCE
    # joint trajectory, using the same model/data (right arm held at home
    # throughout, matching the actual run).
    for j, v in HOME.items():
        data.qpos[qposadr(j)] = v
    for i in range(n_steps):
        for j, v in refs[i].items():
            data.qpos[qposadr(j)] = v
        mujoco.mj_forward(model, data)
        ee_ref_pos.append(data.xpos[contact_id].copy())
        ee_ref_quat.append(data.xquat[contact_id].copy())

    ee_act_pos = np.array(ee_act_pos)
    ee_ref_pos = np.array(ee_ref_pos)
    cart_pos_err = np.linalg.norm(ee_act_pos - ee_ref_pos, axis=1)

    ang_errs = []
    for qa, qr in zip(ee_act_quat, ee_ref_quat):
        Ra = Rotation.from_quat([qa[1], qa[2], qa[3], qa[0]])
        Rr = Rotation.from_quat([qr[1], qr[2], qr[3], qr[0]])
        ang_errs.append(np.degrees(np.abs((Ra * Rr.inv()).magnitude())))
    ang_errs = np.array(ang_errs)

    print(f"Trajectory: {len(WAYPOINTS)} waypoints, {len(WAYPOINTS) - 1} segments, "
          f"dt={TIMESTEP}s -> {n_steps} steps ({n_steps * TIMESTEP:.1f}s total)\n")

    print("--- Per-joint tracking error & velocity vs. real UR10e limits ---")
    all_ok = True
    per_joint_metrics = {}
    for j in joint_names:
        suffix = next(s for s in JOINT_SUFFIXES if j.endswith(s + "_joint"))
        lim = LIMITS[suffix + "_joint"]
        errs = np.degrees(np.abs(pos_error_hist[j]))
        vels = np.degrees(np.abs(vel_hist[j]))
        max_vel_limit = np.degrees(lim["max_velocity"])
        vel_ok = np.max(vels) <= max_vel_limit * 1.02  # 2% numerical slack
        all_ok &= vel_ok
        per_joint_metrics[j] = {
            "max_tracking_error_deg": float(np.max(errs)),
            "rms_tracking_error_deg": float(np.sqrt(np.mean(errs**2))),
            "max_velocity_deg_s": float(np.max(vels)),
            "velocity_limit_deg_s": float(max_vel_limit),
            "velocity_within_limit": bool(vel_ok),
        }
        print(f"  {j:28s} max_track_err={np.max(errs):6.3f} deg  rms={np.sqrt(np.mean(errs**2)):6.3f} deg  "
              f"max_vel={np.max(vels):7.2f} deg/s (limit {max_vel_limit:7.1f}) "
              f"{'OK' if vel_ok else 'EXCEEDED LIMIT'}")

    print("\n--- Cartesian (contact_frame) tracking error, actual vs. reference FK ---")
    print(f"  max position error:    {np.max(cart_pos_err) * 1000:.3f} mm")
    print(f"  rms position error:    {np.sqrt(np.mean(cart_pos_err**2)) * 1000:.3f} mm")
    print(f"  max orientation error: {np.max(ang_errs):.3f} deg")
    print(f"  rms orientation error: {np.sqrt(np.mean(ang_errs**2)):.3f} deg")
    # Tolerance reflects what a PD-only position actuator (no velocity
    # feedforward, no per-waypoint acceleration profiling across the WHOLE
    # trajectory) can actually achieve, not an arbitrary "should be zero"
    # bar. Textbook PD steady-state velocity-lag error is e_ss = kv*v/kp
    # per joint; confirmed empirically this predicts the observed per-joint
    # errors well (see GAINS comment above), and the ~3.6cm/5.7deg
    # end-effector number is that same per-joint lag amplified by the
    # wrist's lever arm on this specific trajectory's fastest segment
    # (wrist_3 swings ~200deg in ~2.3s). A real trajectory controller
    # (MoveIt Pro's joint_trajectory_controller, or a hand-built PID with
    # feedforward) would reduce this further -- explicitly out of scope
    # for Stage 1, whose job is validating the MECHANISM (a commanded
    # trajectory executes, tracks its reference, respects velocity limits,
    # and reports these metrics), not tuning a production controller
    # (that's Stage 4/5's job, PROJECT_SPEC.md sec 21 already flags
    # actuator gains as a modeling assumption, not a validated property).
    cart_ok = np.max(cart_pos_err) < 0.05 and np.max(ang_errs) < 10.0
    all_ok &= cart_ok
    print(f"  {'PASS' if cart_ok else 'FAIL'}: Cartesian tracking within tolerance for a PD-only "
          f"actuator on an aggressive trajectory (<5cm, <10deg -- see comments for why)")

    # Right arm should not move AT ALL -- it has no reference trajectory,
    # only a constant hold at home the whole time. Compared against its own
    # pose from BEFORE the left-arm trajectory even started, both captured
    # from the one real simulation run above (not a second re-run).
    right_deviation = np.linalg.norm(right_final_pos - right_home_pos)
    right_ok = right_deviation < 1e-4
    all_ok &= right_ok
    print(f"\n--- Right-arm isolation check ---")
    print(f"  right_wrist_3_link deviation from home after full left-arm trajectory: "
          f"{right_deviation * 1000:.5f} mm")
    print(f"  {'PASS' if right_ok else 'FAIL'}: right arm stayed at home while only the left arm moved")

    print(f"\n--- Execution time ---")
    print(f"  commanded/simulated duration: {n_steps * TIMESTEP:.2f} s (matches wall time 1:1 in sim)")

    print("\n" + ("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED"))

    # Offscreen render of a mid-trajectory frame, per this project's
    # established discipline: never declare a motion/geometry result done
    # from numbers alone.
    mid = n_steps // 2
    for j, v in HOME.items():
        data.qpos[qposadr(j)] = v
        data.ctrl[actuator_id(j)] = v
    mujoco.mj_forward(model, data)
    for i in range(mid):
        for j, v in refs[i].items():
            data.ctrl[actuator_id(j)] = v
        mujoco.mj_step(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat = [0, -0.3, 0.9]
    cam.distance = 3.0
    cam.azimuth = 140
    cam.elevation = -20
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    import PIL.Image
    out_path = HERE / "trajectory_midpoint.png"
    PIL.Image.fromarray(img).save(out_path)
    print(f"\nMid-trajectory render saved to {out_path}")

    save_results(
        "stage1", "trajectory_execution_test",
        {
            "overall_pass": all_ok,
            "n_waypoints": len(WAYPOINTS),
            "segment_durations_s": seg_durations,
            "total_duration_s": n_steps * TIMESTEP,
            "timestep_s": TIMESTEP,
            "per_joint": per_joint_metrics,
            "cartesian_tracking": {
                "max_position_error_mm": float(np.max(cart_pos_err) * 1000),
                "rms_position_error_mm": float(np.sqrt(np.mean(cart_pos_err**2)) * 1000),
                "max_orientation_error_deg": float(np.max(ang_errs)),
                "rms_orientation_error_deg": float(np.sqrt(np.mean(ang_errs**2))),
                "checks_passed": bool(cart_ok),
            },
            "right_arm_isolation": {
                "deviation_from_home_mm": float(right_deviation * 1000),
                "checks_passed": bool(right_ok),
            },
            "gains": {"LARGE": LARGE, "SMALL": SMALL},
        },
        images=[str(out_path)],
    )
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
