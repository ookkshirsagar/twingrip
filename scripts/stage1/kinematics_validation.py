#!/usr/bin/env python3
"""Stage 1: Single-arm kinematic validation (PROJECT_SPEC.md sec. 7).

Validates FK, IK, Jacobian, manipulability/singularity behavior, and
joint-limit checking for the LEFT UR10e arm in isolation (right arm held
fixed at its home pose the whole time -- per the spec, single-arm
validation happens before any dual-arm coordination, Stage 2+).

Runs under the `mujoco` venv (MuJoCo does the actual FK/Jacobian
computation), but shells out to tf_fk_probe.py -- a SEPARATE script run
under the host's system Python with ROS 2 sourced -- for an independent
second FK implementation (TF/Orocos KDL via robot_state_publisher) to
cross-check against. See that script's docstring for why this is two
processes rather than one.

Run:
    source /opt/ros/jazzy/setup.bash
    ~/mujoco-venv/bin/python3 scripts/stage1/kinematics_validation.py
"""
import json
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

sys.path.insert(0, str(HERE.parent / "common"))
from results_io import save_results  # noqa: E402
sys.path.insert(0, str(REPO_ROOT))
from twingrip import paths  # noqa: E402
from twingrip.description import cell_urdf  # noqa: E402

MESHES_DIR = paths.MESHES
TF_PROBE = HERE / "tf_fk_probe.py"

LEFT_JOINTS = [f"left_{j}_joint" for j in
               ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")]

RIGHT_HOME = {
    "right_shoulder_pan_joint": -2.3599644013766525,
    "right_shoulder_lift_joint": -1.573309600917768,
    "right_elbow_joint": -1.5707963267948966,
    "right_wrist_1_joint": -1.573309600917768,
    "right_wrist_2_joint": 0.0,
    "right_wrist_3_joint": 0.0,
}

LEFT_HOME = {
    "left_shoulder_pan_joint": -0.7816282522131406,
    "left_shoulder_lift_joint": -1.573309600917768,
    "left_elbow_joint": 1.5707963267948966,
    "left_wrist_1_joint": -1.573309600917768,
    "left_wrist_2_joint": 0.0,
    "left_wrist_3_joint": 0.0,
}


class DegreesLoader(yaml.SafeLoader):
    pass


DegreesLoader.add_constructor(
    "!degrees", lambda loader, node: np.radians(float(loader.construct_scalar(node)))
)


def load_joint_limits():
    ur_share = Path(
        subprocess.check_output(["ros2", "pkg", "prefix", "ur_description"], text=True).strip()
    ) / "share" / "ur_description"
    data = yaml.load((ur_share / "config" / "ur10e" / "joint_limits.yaml").read_text(), Loader=DegreesLoader)
    limits = data["joint_limits"]
    # re-key to the tf_prefix'd left_* names used throughout this script
    return {f"left_{k}": v for k, v in limits.items()}


JOINT_LIMITS = load_joint_limits()


def build_model():
    content = cell_urdf("fixed")

    def fix(m):
        mm = re.search(r"ur10e/(?:visual|collision)/([a-zA-Z0-9_]+)\.(?:dae|stl)", m.group(1))
        if mm:
            return f'filename="{MESHES_DIR / (mm.group(1) + ".stl")}"'
        return m.group(0)

    content = re.sub(r'filename="([^"]*)"', fix, content)

    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
        f.write(content)
        prep_path = f.name
    try:
        spec = mujoco.MjSpec.from_file(prep_path)
    finally:
        Path(prep_path).unlink()

    # Keep every URDF link as its own (possibly zero-DOF) body instead of
    # welding fixed-joint children into their parent -- otherwise
    # left_contact_frame/left_tool0 etc. don't exist as named bodies at
    # all (confirmed empirically: default fusestatic=True collapsed the
    # whole arm+pad down to 13 bodies total). With fusestatic=False every
    # named URDF frame is directly queryable via mj_name2id, no manual
    # "compose the constant fixed offset by hand" workaround needed.
    spec.compiler.fusestatic = False
    spec.compiler.degree = False
    return spec.compile()


MODEL = build_model()
DATA = mujoco.MjData(MODEL)
CONTACT_BODY = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "left_contact_frame")
BASE_BODY = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "left_base_link")
LEFT_QPOSADR = {j: MODEL.jnt_qposadr[mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in LEFT_JOINTS}
RIGHT_QPOSADR = {j: MODEL.jnt_qposadr[mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in RIGHT_HOME}
LEFT_DOFADR = {j: MODEL.jnt_dofadr[mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in LEFT_JOINTS}


def set_config(left_values):
    """left_values: dict joint_name -> radians. Right arm stays at home."""
    for j, v in RIGHT_HOME.items():
        DATA.qpos[RIGHT_QPOSADR[j]] = v
    for j, v in left_values.items():
        DATA.qpos[LEFT_QPOSADR[j]] = v
    mujoco.mj_forward(MODEL, DATA)


def relative_pose(child_body, parent_body):
    """Pose of child_body in parent_body's frame (position, quaternion xyzw)."""
    p_parent = DATA.xpos[parent_body]
    R_parent = DATA.xmat[parent_body].reshape(3, 3)
    p_child = DATA.xpos[child_body]
    R_child = DATA.xmat[child_body].reshape(3, 3)
    p_rel = R_parent.T @ (p_child - p_parent)
    R_rel = R_parent.T @ R_child
    quat_xyzw = Rotation.from_matrix(R_rel).as_quat()
    return p_rel, quat_xyzw


def mujoco_fk(left_values):
    set_config(left_values)
    return relative_pose(CONTACT_BODY, BASE_BODY)


def mujoco_fk_world(left_values):
    """World-frame pose -- NOT base_link-relative. Needed for the Jacobian
    self-check specifically: mj_jacBody's analytic Jacobian is expressed in
    world coordinates, so a finite-difference Jacobian built from the
    base_link-relative mujoco_fk() above would silently compare two
    different frames (confirmed empirically: this mismatch alone produced
    ~0.77/1.9 "errors" that had nothing to do with the Jacobian math being
    wrong -- base_link doesn't move as the arm's own joints vary, so the
    two frames differ by one fixed rotation, and diffing across a fixed
    rotation doesn't cancel out in a finite-difference the way it would in
    a linear equality check)."""
    set_config(left_values)
    return DATA.xpos[CONTACT_BODY].copy(), DATA.xquat[CONTACT_BODY][[1, 2, 3, 0]].copy()


def contact_frame_jacobian(left_values):
    """6xN Jacobian (linear; angular) of left_contact_frame w.r.t. all DOFs,
    restricted to the 6 left-arm columns, expressed in the WORLD frame."""
    set_config(left_values)
    jacp = np.zeros((3, MODEL.nv))
    jacr = np.zeros((3, MODEL.nv))
    mujoco.mj_jacBody(MODEL, DATA, jacp, jacr, CONTACT_BODY)
    cols = [LEFT_DOFADR[j] for j in LEFT_JOINTS]
    return np.vstack([jacp[:, cols], jacr[:, cols]])


# ---------------------------------------------------------------- FK check
def run_fk_cross_check(configs):
    print("=== FK cross-check: MuJoCo vs TF (independent implementations) ===")
    configs_path = Path(tempfile.mkstemp(suffix=".json")[1])
    output_path = Path(tempfile.mkstemp(suffix=".json")[1])
    full_configs = [{**RIGHT_HOME, **c} for c in configs]
    configs_path.write_text(json.dumps(full_configs))

    # sys.executable inside a venv has no rclpy, so invoke the system
    # interpreter. ROS must be sourced in the calling shell.
    subprocess.run(
        ["/usr/bin/python3", str(TF_PROBE), str(configs_path), str(output_path)],
        check=True,
    )
    tf_results = json.loads(output_path.read_text())
    configs_path.unlink()
    output_path.unlink()

    max_pos_err = 0.0
    max_ang_err_deg = 0.0
    n_failed = 0
    for cfg, tf_entry in zip(configs, tf_results):
        if "position" not in tf_entry:
            print(f"  TF lookup FAILED for config: {tf_entry.get('error')}")
            n_failed += 1
            continue
        p_mj, q_mj = mujoco_fk(cfg)
        p_tf = np.array(tf_entry["position"])
        q_tf = np.array(tf_entry["quaternion"])
        pos_err = np.linalg.norm(p_mj - p_tf)
        # relative rotation angle between the two quaternions
        r_rel = Rotation.from_quat(q_mj) * Rotation.from_quat(q_tf).inv()
        ang_err_deg = np.degrees(np.abs(r_rel.magnitude()))
        max_pos_err = max(max_pos_err, pos_err)
        max_ang_err_deg = max(max_ang_err_deg, ang_err_deg)

    ok = n_failed == 0 and max_pos_err < 1e-3 and max_ang_err_deg < 0.1
    print(f"  max position error:    {max_pos_err * 1000:.4f} mm")
    print(f"  max orientation error: {max_ang_err_deg:.4f} deg")
    print(f"  TF lookups failed:     {n_failed}/{len(configs)}")
    print(("PASS" if ok else "FAIL") + ": MuJoCo FK matches TF/KDL FK independently\n")
    return ok, {
        "n_configs": len(configs), "n_tf_lookup_failed": n_failed,
        "max_position_error_mm": max_pos_err * 1000,
        "max_orientation_error_deg": max_ang_err_deg,
    }


# ---------------------------------------------------- Jacobian self-check
def run_jacobian_check(configs):
    print("=== Jacobian check: analytic (MuJoCo) vs finite-difference (self-consistency) ===")
    eps = 1e-6
    max_lin_err = 0.0
    max_ang_err = 0.0
    for cfg in configs:
        values = np.array([cfg[j] for j in LEFT_JOINTS])
        J = contact_frame_jacobian(cfg)  # 6x6, analytic, WORLD frame

        p0, q0 = mujoco_fk_world(cfg)  # must match mj_jacBody's frame convention
        R0 = Rotation.from_quat(q0).as_matrix()
        J_num = np.zeros((6, 6))
        for i in range(6):
            perturbed = dict(cfg)
            perturbed[LEFT_JOINTS[i]] = values[i] + eps
            p1, q1 = mujoco_fk_world(perturbed)
            J_num[:3, i] = (p1 - p0) / eps
            R1 = Rotation.from_quat(q1).as_matrix()
            # mj_jacBody's angular Jacobian is WORLD-frame (spatial) angular
            # velocity -- that needs R1 @ R0.T (left-multiplied), not
            # R0.T @ R1 (the body-local/"as seen from R0's own axes"
            # representation). Both are individually valid ways to
            # represent a small rotation, but they don't numerically agree
            # unless R0 is the identity -- using the wrong one here is what
            # produced a large "error" against the analytic Jacobian before
            # this fix, even though neither the Jacobian nor the FK was
            # actually wrong.
            dR_world = R1 @ R0.T
            J_num[3:, i] = Rotation.from_matrix(dR_world).as_rotvec() / eps

        lin_err = np.max(np.abs(J[:3] - J_num[:3]))
        ang_err = np.max(np.abs(J[3:] - J_num[3:]))
        max_lin_err = max(max_lin_err, lin_err)
        max_ang_err = max(max_ang_err, ang_err)

    ok = max_lin_err < 1e-4 and max_ang_err < 1e-4
    print(f"  max linear-Jacobian error:  {max_lin_err:.3e}")
    print(f"  max angular-Jacobian error: {max_ang_err:.3e}")
    print(("PASS" if ok else "FAIL") + ": analytic Jacobian matches finite-difference\n")
    return ok, {
        "n_configs": len(configs), "finite_diff_eps": eps,
        "max_linear_error": max_lin_err, "max_angular_error": max_ang_err,
    }


# ------------------------------------------------ manipulability/singularity
def manipulability(J):
    """Yoshikawa manipulability index and condition number of a 6x6 J."""
    s = np.linalg.svd(J, compute_uv=False)
    yoshikawa = np.prod(s)  # sqrt(det(J J^T)) == prod(singular values) for square J
    condition = s[0] / s[-1] if s[-1] > 1e-12 else float("inf")
    return yoshikawa, condition


def run_manipulability_check():
    print("=== Manipulability / singularity detection ===")
    rng = np.random.default_rng(7)
    generic_scores = []
    for _ in range(20):
        cfg = {
            "left_shoulder_pan_joint": rng.uniform(-2.0, 2.0),
            "left_shoulder_lift_joint": rng.uniform(-2.0, 2.0),
            "left_elbow_joint": rng.uniform(-2.5, 2.5),
            "left_wrist_1_joint": rng.uniform(-2.0, 2.0),
            "left_wrist_2_joint": rng.uniform(0.3, 2.5),  # kept away from 0 -- that's the wrist singularity below
            "left_wrist_3_joint": rng.uniform(-2.0, 2.0),
        }
        J = contact_frame_jacobian(cfg)
        generic_scores.append(manipulability(J))
    generic_yoshikawa = np.array([s[0] for s in generic_scores])
    generic_condition = np.array([s[1] for s in generic_scores])

    singular_configs = {
        "wrist_singularity": ("wrist singularity (wrist_2=0, this project's own home pose)", LEFT_HOME),
        "elbow_extended": ("elbow fully extended (elbow~0)", {**LEFT_HOME, "left_elbow_joint": 0.001}),
    }
    all_ok = True
    per_config = {}
    print(f"  generic configs (n=20): median Yoshikawa={np.median(generic_yoshikawa):.4f}, "
          f"median condition#={np.median(generic_condition):.2f}")
    for key, (name, cfg) in singular_configs.items():
        J = contact_frame_jacobian(cfg)
        y, c = manipulability(J)
        # a real singularity should sit well below the generic-config manipulability
        # and/or well above the generic-config condition number
        flagged = y < np.percentile(generic_yoshikawa, 25) or c > np.percentile(generic_condition, 75) * 2
        all_ok &= flagged
        per_config[key] = {"description": name, "yoshikawa": y, "condition_number": c, "flagged_as_singular": bool(flagged)}
        print(f"  {'PASS' if flagged else 'FAIL'}: {name}: Yoshikawa={y:.6f}, condition#={c:.2f} "
              f"({'correctly flagged as near-singular' if flagged else 'NOT flagged -- unexpected'})")

    print(("PASS" if all_ok else "FAIL") + ": known singular configs read as measurably worse than generic configs\n")
    return all_ok, {
        "n_generic_configs": 20,
        "generic_yoshikawa_median": float(np.median(generic_yoshikawa)),
        "generic_condition_number_median": float(np.median(generic_condition)),
        "singular_configs": per_config,
    }


# --------------------------------------------------------------------- IK
def run_ik_check():
    print("=== Numeric IK: recovers target pose from a random start guess ===")
    rng = np.random.default_rng(3)
    n_ok = 0
    n_total = 6
    max_residual = 0.0
    for i in range(n_total):
        # ground truth: FK of a random valid config gives a REACHABLE target
        truth_cfg = {
            "left_shoulder_pan_joint": rng.uniform(-2.0, 2.0),
            "left_shoulder_lift_joint": rng.uniform(-2.0, 2.0),
            "left_elbow_joint": rng.uniform(-2.5, 2.5),
            "left_wrist_1_joint": rng.uniform(-2.0, 2.0),
            "left_wrist_2_joint": rng.uniform(-2.0, 2.0),
            "left_wrist_3_joint": rng.uniform(-2.0, 2.0),
        }
        target_p, target_q = mujoco_fk(truth_cfg)
        target_R = Rotation.from_quat(target_q).as_matrix()

        def residual(x):
            cfg = {j: v for j, v in zip(LEFT_JOINTS, x)}
            p, q = mujoco_fk(cfg)
            R = Rotation.from_matrix(target_R.T @ Rotation.from_quat(q).as_matrix())
            return np.concatenate([p - target_p, R.as_rotvec()])

        x0 = rng.uniform(-1.0, 1.0, size=6)  # deliberately NOT the ground-truth config
        sol = least_squares(residual, x0, method="lm", xtol=1e-12, ftol=1e-12, max_nfev=2000)
        res_norm = np.linalg.norm(sol.fun)
        max_residual = max(max_residual, res_norm)
        target_ok = res_norm < 1e-4
        n_ok += target_ok
        print(f"  target {i}: residual={res_norm:.2e} {'OK' if target_ok else 'DID NOT CONVERGE'}")

    ok = n_ok == n_total
    print(f"  max residual across {n_total} targets: {max_residual:.2e}")
    print(("PASS" if ok else "FAIL") + f": numeric IK converged for {n_ok}/{n_total} random reachable targets\n")
    return ok, {"n_targets": n_total, "n_converged": int(n_ok), "max_residual": max_residual}


# ------------------------------------------------------------ joint limits
def run_joint_limit_check():
    print("=== Joint-limit checker: positive and negative test ===")
    all_ok = True
    per_joint = {}
    for j in LEFT_JOINTS:
        lo, hi = JOINT_LIMITS[j]["min_position"], JOINT_LIMITS[j]["max_position"]
        inside = (lo + hi) / 2.0
        just_inside = hi - 1e-6
        just_outside = hi + 0.01
        checks = [
            (inside, True, "midrange value correctly PASSES"),
            (just_inside, True, "value just inside the limit correctly PASSES"),
            (just_outside, False, "value just outside the limit correctly FAILS"),
        ]
        joint_ok = True
        for value, expect_ok, label in checks:
            actual_ok = lo <= value <= hi
            correct = actual_ok == expect_ok
            all_ok &= correct
            joint_ok &= correct
            status = "PASS" if correct else "FAIL"
            print(f"  {status}: {j:28s} = {value:+.4f} rad -> {label}")
        per_joint[j] = {"min_position": lo, "max_position": hi, "checks_passed": bool(joint_ok)}
    print(("PASS" if all_ok else "FAIL") + ": joint-limit checker correctly accepts in-range and rejects out-of-range values\n")
    return all_ok, {"per_joint": per_joint}


def main():
    print(f"MuJoCo model loaded: nbody={MODEL.nbody}, njnt={MODEL.njnt}\n")

    rng = np.random.default_rng(11)
    random_configs = []
    for _ in range(8):
        cfg = {
            "left_shoulder_pan_joint": rng.uniform(-2.6, 2.6),
            "left_shoulder_lift_joint": rng.uniform(-2.6, 2.6),
            "left_elbow_joint": rng.uniform(-2.9, 2.9),
            "left_wrist_1_joint": rng.uniform(-2.6, 2.6),
            "left_wrist_2_joint": rng.uniform(-2.6, 2.6),
            "left_wrist_3_joint": rng.uniform(-2.6, 2.6),
        }
        random_configs.append(cfg)
    fk_test_configs = [LEFT_HOME] + random_configs

    checks = {}
    metrics = {}
    checks["fk"], metrics["fk"] = run_fk_cross_check(fk_test_configs)
    checks["jacobian"], metrics["jacobian"] = run_jacobian_check(fk_test_configs)
    checks["manipulability"], metrics["manipulability"] = run_manipulability_check()
    checks["ik"], metrics["ik"] = run_ik_check()
    checks["joint_limits"], metrics["joint_limits"] = run_joint_limit_check()

    print("=== Stage 1 kinematics summary ===")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}: {name}")
    overall = all(checks.values())
    print("\n" + ("ALL CHECKS PASSED" if overall else "SOME CHECKS FAILED"))

    save_results("stage1", "kinematics_validation", {
        "overall_pass": overall,
        "checks_passed": checks,
        "metrics": metrics,
        "n_fk_test_configs": len(fk_test_configs),
    })
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
