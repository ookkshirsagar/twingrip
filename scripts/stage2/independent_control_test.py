#!/usr/bin/env python3
"""Stage 2: Dual-arm independent control (PROJECT_SPEC.md sec. 8).

Both robots move simultaneously toward the cube using PREDEFINED,
INDEPENDENTLY-PLANNED trajectories -- no shared timing, no knowledge of
the other arm's real-time state, no attempt to actually grasp (cube not
yet manipulated, per the spec). Purpose is exactly what the spec states:
establish a baseline for what happens with zero coordination, to motivate
why Stage 3+ (cooperative grasp establishment, coordinated control) is
actually necessary rather than assumed.

Each arm's target is computed independently, "as if it were the only
robot in the room": a pre-grasp point offset from the cube's center along
the straight line from THAT arm's own base to the cube, with the pad
oriented to face the cube. This mirrors how an independent single-arm
planner would naturally choose a target with no notion of a shared grasp
axis -- and (this is the point) the two independently-chosen approach
directions are NOT antiparallel, so even a perfect execution of both
trajectories does not leave the pads in a valid pinch configuration.

Metrics (per PROJECT_SPEC.md sec. 8): relative position/orientation error
(actual final relative pad pose vs. an ideal antiparallel pinch), a
synchronization error (the two arms' independently-computed trajectory
durations differ -- nothing makes them arrive together), minimum
end-effector-to-end-effector distance throughout the motion, joint
velocities vs. real limits, and manipulability at each arm's final pose.

Run:
    source /opt/ros/jazzy/setup.bash
    ~/mujoco-venv/bin/python3 scripts/stage2/independent_control_test.py
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import mujoco
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from twingrip import paths  # noqa: E402
from twingrip.description import cell_urdf  # noqa: E402
MESHES_DIR = paths.MESHES

sys.path.insert(0, str(HERE.parent / "common"))
from results_io import save_results  # noqa: E402

ARMS = ("left", "right")
JOINT_SUFFIXES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")

# Same trajectory-tracking-tuned gains as Stage 1's trajectory_execution_test.py
# (kp x4, kv x2 over build_scene.py's holding-only gains, same damping ratio) --
# see that script's comment for the derivation. Reused here unchanged since
# both scripts are tracking a moving joint-space reference, not just holding.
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

CUBE_SIZE = 0.12
STANDOFF = 0.15  # m short of the cube's center along each arm's own approach line
TIMESTEP = 0.002
MIN_SEGMENT_DURATION = 2.0
QUINTIC_PEAK_SLOPE = 1.875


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

    spec.compiler.fusestatic = False  # keep contact_frame/base_link addressable by name
    spec.compiler.degree = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = TIMESTEP

    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, 0],
                             rgba=[0.85, 0.85, 0.85, 1.0])

    for b in spec.bodies:
        if ("left_" in b.name or "right_" in b.name) and "table" not in b.name:
            b.gravcomp = 1.0

    # Collision disabled: this stage measures independent-motion kinematics,
    # not contact -- same precedent as Stage 0/Stage 1's bring-up. Whether
    # the arms WOULD have collided is instead captured quantitatively via
    # the minimum end-effector distance metric below.
    for g in spec.geoms:
        g.conaffinity = 0

    for j in spec.joints:
        suffix = next(s for s in JOINT_SUFFIXES if j.name.endswith(s + "_joint"))
        g = GAINS[suffix]
        lim = LIMITS[suffix + "_joint"]
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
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

    return spec.compile()


MODEL = build_model()
DATA = mujoco.MjData(MODEL)

JOINT_NAMES = {arm: [f"{arm}_{s}_joint" for s in JOINT_SUFFIXES] for arm in ARMS}
QPOSADR = {j: MODEL.jnt_qposadr[mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, j)]
           for arm in ARMS for j in JOINT_NAMES[arm]}
DOFADR = {j: MODEL.jnt_dofadr[mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, j)]
          for arm in ARMS for j in JOINT_NAMES[arm]}
ACT_ID = {j: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_ACTUATOR, j)
          for arm in ARMS for j in JOINT_NAMES[arm]}
CONTACT_BODY = {arm: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_contact_frame") for arm in ARMS}
BASE_BODY = {arm: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_base_link") for arm in ARMS}
CUBE_BODY = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "cube_link")


def set_full_config(config):
    for j, v in config.items():
        DATA.qpos[QPOSADR[j]] = v
    mujoco.mj_forward(MODEL, DATA)


def fk_world(arm, arm_values):
    """World-frame (position, quaternion-xyzw) of `arm`'s contact_frame,
    with the OTHER arm held at home (matches every other stage's
    single-arm-varies convention, but here used per-arm during target
    solving before the actual simultaneous-motion simulation)."""
    config = dict(HOME)
    config.update({j: v for j, v in zip(JOINT_NAMES[arm], arm_values)})
    set_full_config(config)
    body = CONTACT_BODY[arm]
    return DATA.xpos[body].copy(), DATA.xquat[body][[1, 2, 3, 0]].copy()


def jacobian_world(arm, arm_values):
    config = dict(HOME)
    config.update({j: v for j, v in zip(JOINT_NAMES[arm], arm_values)})
    set_full_config(config)
    jacp = np.zeros((3, MODEL.nv))
    jacr = np.zeros((3, MODEL.nv))
    mujoco.mj_jacBody(MODEL, DATA, jacp, jacr, CONTACT_BODY[arm])
    cols = [DOFADR[j] for j in JOINT_NAMES[arm]]
    return np.vstack([jacp[:, cols], jacr[:, cols]])


def manipulability(J):
    s = np.linalg.svd(J, compute_uv=False)
    return float(np.prod(s)), float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")


def solve_ik(arm, target_p, target_q, x0):
    target_R = Rotation.from_quat(target_q).as_matrix()

    def residual(x):
        p, q = fk_world(arm, x)
        R = Rotation.from_matrix(target_R.T @ Rotation.from_quat(q).as_matrix())
        return np.concatenate([p - target_p, R.as_rotvec()])

    # BOUNDED search (real joint limits), not method="lm" -- this project
    # already learned this lesson once during the Stage 0 home-pose
    # derivation: an unbounded least_squares near a wrist singularity
    # (wrist_2~0, which decouples wrist_1/wrist_3 into a redundant pair
    # that trades off along a near-zero-residual direction) can run away
    # to a multi-thousand-degree "solution" that is a real zero of the
    # residual but physically meaningless. Confirmed hitting exactly this
    # again here on the first attempt (wrist_1 target ~14000deg from home,
    # implying a 170s+ "trajectory"). method="trf" with bounds keeps the
    # search inside each joint's real UR10e range.
    lo = np.array([LIMITS[s + "_joint"]["min_position"] for s in JOINT_SUFFIXES])
    hi = np.array([LIMITS[s + "_joint"]["max_position"] for s in JOINT_SUFFIXES])
    sol = least_squares(residual, x0, method="trf", bounds=(lo, hi),
                         xtol=1e-14, ftol=1e-14, max_nfev=4000)
    return sol.x, np.linalg.norm(sol.fun)


def lookat_quat(z_axis):
    """Rotation with local +Z = z_axis (world), matching
    flat_pad_end_effector.urdf.xacro's contact_frame convention (+Z is the
    outward pad normal) -- built with a minimal-twist secondary axis."""
    z = z_axis / np.linalg.norm(z_axis)
    up_ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z, up_ref)) > 0.98:
        up_ref = np.array([0.0, 1.0, 0.0])
    x = np.cross(up_ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    return Rotation.from_matrix(R).as_quat()


def quintic(tau):
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def segment_duration_for_limits(cfg_a, cfg_b, min_duration, margin=0.9):
    needed = min_duration
    for j in cfg_a:
        suffix = next(s for s in JOINT_SUFFIXES if j.endswith(s + "_joint"))
        vel_limit = LIMITS[suffix + "_joint"]["max_velocity"]
        delta = abs(cfg_b[j] - cfg_a[j])
        if delta < 1e-9:
            continue
        needed = max(needed, QUINTIC_PEAK_SLOPE * delta / (vel_limit * margin))
    return needed


def reference_at(t, cfg_a, cfg_b, duration):
    """Per-joint reference at time t: quintic-interpolated within [0,duration],
    clamped to cfg_b once t >= duration (this arm's own trajectory is done,
    it just holds -- nothing synchronizes it with the other arm)."""
    tau = min(max(t / duration, 0.0), 1.0)
    s = quintic(tau)
    return {j: cfg_a[j] + s * (cfg_b[j] - cfg_a[j]) for j in cfg_a}


def main():
    print("=== Stage 2: dual-arm independent control ===\n")

    set_full_config(HOME)
    cube_center = DATA.xpos[CUBE_BODY].copy() + np.array([0, 0, CUBE_SIZE / 2])
    print(f"Cube center (world): {cube_center}\n")

    targets = {}
    home_arm_values = {arm: [HOME[j] for j in JOINT_NAMES[arm]] for arm in ARMS}
    for arm in ARMS:
        base_pos = DATA.xpos[BASE_BODY[arm]].copy()
        approach_dir = cube_center - base_pos
        approach_dir /= np.linalg.norm(approach_dir)
        target_p = cube_center - approach_dir * STANDOFF
        target_q = lookat_quat(approach_dir)  # pad normal (+Z) points toward the cube
        x_sol, residual = solve_ik(arm, target_p, target_q, np.array(home_arm_values[arm]))
        targets[arm] = {
            "config": {j: v for j, v in zip(JOINT_NAMES[arm], x_sol)},
            "target_p": target_p, "target_q": target_q,
            "approach_dir": approach_dir, "ik_residual": residual,
        }
        print(f"{arm} arm: base={base_pos}, approach_dir={approach_dir}, "
              f"target_p={target_p}, IK residual={residual:.2e}")
    print()

    home_cfg = {arm: {j: HOME[j] for j in JOINT_NAMES[arm]} for arm in ARMS}
    durations = {arm: segment_duration_for_limits(home_cfg[arm], targets[arm]["config"], MIN_SEGMENT_DURATION)
                 for arm in ARMS}
    sync_error_s = abs(durations["left"] - durations["right"])
    print(f"Independently-computed trajectory durations: left={durations['left']:.2f}s, "
          f"right={durations['right']:.2f}s -> synchronization error = {sync_error_s:.2f}s\n")

    total_duration = max(durations.values()) + 0.5  # small settle margin after the slower arm finishes
    n_steps = int(round(total_duration / TIMESTEP))

    for arm in ARMS:
        for j, v in home_cfg[arm].items():
            DATA.qpos[QPOSADR[j]] = v
            DATA.ctrl[ACT_ID[j]] = v
    mujoco.mj_forward(MODEL, DATA)

    ee_dist_hist = []
    pos_error_hist = {arm: {j: [] for j in JOINT_NAMES[arm]} for arm in ARMS}
    vel_hist = {arm: {j: [] for j in JOINT_NAMES[arm]} for arm in ARMS}

    for step in range(n_steps):
        t = step * TIMESTEP
        for arm in ARMS:
            ref = reference_at(t, home_cfg[arm], targets[arm]["config"], durations[arm])
            for j, v in ref.items():
                DATA.ctrl[ACT_ID[j]] = v
        mujoco.mj_step(MODEL, DATA)

        for arm in ARMS:
            ref = reference_at(t, home_cfg[arm], targets[arm]["config"], durations[arm])
            for j in JOINT_NAMES[arm]:
                pos_error_hist[arm][j].append(DATA.qpos[QPOSADR[j]] - ref[j])
                vel_hist[arm][j].append(DATA.qvel[DOFADR[j]])

        ee_dist_hist.append(np.linalg.norm(DATA.xpos[CONTACT_BODY["left"]] - DATA.xpos[CONTACT_BODY["right"]]))

    ee_dist_hist = np.array(ee_dist_hist)
    final_left_p, final_left_q = DATA.xpos[CONTACT_BODY["left"]].copy(), DATA.xquat[CONTACT_BODY["left"]][[1, 2, 3, 0]].copy()
    final_right_p, final_right_q = DATA.xpos[CONTACT_BODY["right"]].copy(), DATA.xquat[CONTACT_BODY["right"]][[1, 2, 3, 0]].copy()

    print("--- Per-joint tracking & velocity (both arms) ---")
    all_ok = True
    per_joint_metrics = {}
    for arm in ARMS:
        for j in JOINT_NAMES[arm]:
            suffix = next(s for s in JOINT_SUFFIXES if j.endswith(s + "_joint"))
            lim = LIMITS[suffix + "_joint"]
            errs = np.degrees(np.abs(pos_error_hist[arm][j]))
            vels = np.degrees(np.abs(vel_hist[arm][j]))
            max_vel_limit = np.degrees(lim["max_velocity"])
            vel_ok = np.max(vels) <= max_vel_limit * 1.02
            all_ok &= vel_ok
            per_joint_metrics[j] = {
                "max_tracking_error_deg": float(np.max(errs)),
                "rms_tracking_error_deg": float(np.sqrt(np.mean(errs**2))),
                "max_velocity_deg_s": float(np.max(vels)),
                "velocity_limit_deg_s": float(max_vel_limit),
                "velocity_within_limit": bool(vel_ok),
            }
            print(f"  {j:28s} max_err={np.max(errs):6.3f} deg  max_vel={np.max(vels):7.2f} deg/s "
                  f"(limit {max_vel_limit:7.1f}) {'OK' if vel_ok else 'EXCEEDED LIMIT'}")

    print(f"\n--- End-effector separation ---")
    print(f"  min distance during motion: {np.min(ee_dist_hist) * 1000:.1f} mm")
    print(f"  final distance:             {ee_dist_hist[-1] * 1000:.1f} mm")

    # "Ideal" pinch reference: pads antiparallel (dot = -1), separated by
    # exactly the cube size, both centered on the cube -- NOT commanded to
    # either arm (neither arm has any notion of the other, by design of
    # this stage); computed only as the yardstick for how far independent
    # planning actually is from a valid cooperative grasp.
    actual_dot = float(np.dot(
        Rotation.from_quat(final_left_q).as_matrix()[:, 2],
        Rotation.from_quat(final_right_q).as_matrix()[:, 2],
    ))
    orientation_error_deg = float(np.degrees(np.arccos(np.clip(-actual_dot, -1.0, 1.0))))
    final_center = (final_left_p + final_right_p) / 2.0
    cube_center_error_mm = float(np.linalg.norm(final_center - cube_center) * 1000)
    separation_error_mm = float(abs(ee_dist_hist[-1] - CUBE_SIZE) * 1000)

    print(f"\n--- Final relative pose vs. an ideal (uncommanded) pinch target ---")
    print(f"  pad-normal dot product: {actual_dot:+.4f} (ideal: -1.0000)")
    print(f"  orientation error from antiparallel: {orientation_error_deg:.2f} deg")
    print(f"  separation vs. cube size ({CUBE_SIZE * 1000:.0f}mm): {separation_error_mm:.1f} mm off")
    print(f"  midpoint-to-cube-center error: {cube_center_error_mm:.1f} mm")

    # Snapshot BOTH arms' final qpos BEFORE calling jacobian_world for
    # either one: jacobian_world -> set_full_config sets the WHOLE model
    # (home for whichever arm isn't its argument) as a side effect on the
    # shared DATA object. Reading arm B's "final" qpos AFTER already
    # calling jacobian_world("A", ...) picks up arm B's HOME value instead
    # of its actual simulated final pose -- confirmed empirically: this
    # exact bug made the right arm's manipulability read as computed AT
    # HOME (which happens to sit at wrist_2=0, itself a known singularity
    # per Stage 1 -- hence the suspicious "condition#=inf" that looked
    # like a real finding but was actually contaminated input).
    x_final = {arm: np.array([DATA.qpos[QPOSADR[j]] for j in JOINT_NAMES[arm]]) for arm in ARMS}
    manip = {}
    for arm in ARMS:
        J = jacobian_world(arm, x_final[arm])
        y, c = manipulability(J)
        manip[arm] = {"yoshikawa": y, "condition_number": c}
    print(f"\n--- Manipulability at final pose ---")
    for arm in ARMS:
        print(f"  {arm}: Yoshikawa={manip[arm]['yoshikawa']:.4f}, condition#={manip[arm]['condition_number']:.2f}")

    # This stage's PASS bar is about the mechanism (both arms execute their
    # own independent trajectories correctly, without secretly colliding or
    # violating limits) -- NOT about achieving a good grasp pose, since by
    # design nothing here tries to. A wide orientation/position mismatch at
    # the end is the EXPECTED, spec-intended result (see module docstring),
    # not a failure of this script.
    mechanism_ok = all_ok and np.min(ee_dist_hist) > 0.05  # never implausibly close/overlapping
    print(f"\n{'PASS' if mechanism_ok else 'FAIL'}: both arms executed their independent trajectories "
          f"correctly (limits respected, no implausible overlap)")
    print(f"Uncoordinated-grasp gap (expected to be nontrivial by design): "
          f"{orientation_error_deg:.1f} deg orientation, {separation_error_mm:.1f}mm separation error")

    set_full_config(HOME)
    for arm in ARMS:
        for j, v in targets[arm]["config"].items():
            DATA.qpos[QPOSADR[j]] = v
    mujoco.mj_forward(MODEL, DATA)
    renderer = mujoco.Renderer(MODEL, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat = [0, -0.5, 0.8]
    cam.distance = 2.5
    cam.azimuth = 90
    cam.elevation = -25
    renderer.update_scene(DATA, camera=cam)
    import PIL.Image
    out_path = HERE / "independent_control_final.png"
    PIL.Image.fromarray(renderer.render()).save(out_path)
    print(f"\nFinal-pose render saved to {out_path}")

    save_results(
        "stage2", "independent_control_test",
        {
            "overall_pass": bool(mechanism_ok),
            "cube_center": cube_center,
            "targets": {
                arm: {
                    "target_position": targets[arm]["target_p"],
                    "approach_direction": targets[arm]["approach_dir"],
                    "ik_residual": targets[arm]["ik_residual"],
                }
                for arm in ARMS
            },
            "trajectory_durations_s": durations,
            "synchronization_error_s": sync_error_s,
            "per_joint": per_joint_metrics,
            "end_effector_separation": {
                "min_distance_mm": float(np.min(ee_dist_hist) * 1000),
                "final_distance_mm": float(ee_dist_hist[-1] * 1000),
            },
            "uncoordinated_grasp_gap": {
                "pad_normal_dot_product": actual_dot,
                "orientation_error_from_antiparallel_deg": orientation_error_deg,
                "separation_error_vs_cube_size_mm": separation_error_mm,
                "midpoint_to_cube_center_error_mm": cube_center_error_mm,
                "note": "expected to be nontrivial by design -- this IS Stage 2's finding, "
                        "not a defect: independent per-arm planning does not produce a valid "
                        "pinch grasp, motivating Stage 3 (cooperative grasp establishment).",
            },
            "manipulability_at_final_pose": manip,
        },
        images=[str(out_path)],
    )
    sys.exit(0 if mechanism_ok else 1)


if __name__ == "__main__":
    main()
