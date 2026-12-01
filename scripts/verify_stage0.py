#!/usr/bin/env python3
"""Stage 0 verification (PROJECT_SPEC.md sec. 6): confirm the dual-arm cell
processes to a valid, fully-connected URDF and that the committed home pose
respects the UR10e's real joint limits.

Run:
    source /opt/ros/jazzy/setup.bash
    python3 scripts/verify_stage0.py
"""
import subprocess
import sys
from pathlib import Path

import yaml


class DegreesLoader(yaml.SafeLoader):
    pass


def _degrees_constructor(loader, node):
    import math
    return math.radians(float(loader.construct_scalar(node)))


DegreesLoader.add_constructor("!degrees", _degrees_constructor)

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG = REPO_ROOT / "src" / "dual_arm_description"
sys.path.insert(0, str(REPO_ROOT))
from twingrip.description import cell_urdf  # noqa: E402
UR_DESCRIPTION_SHARE = Path(
    subprocess.check_output(
        ["ros2", "pkg", "prefix", "ur_description"], text=True
    ).strip()
) / "share" / "ur_description"


def check_urdf_connectivity():
    tmp_urdf = REPO_ROOT / "scripts" / ".verify_stage0.urdf"
    tmp_urdf.write_text(cell_urdf("fixed"))
    result = subprocess.run(
        ["check_urdf", str(tmp_urdf)], capture_output=True, text=True
    )
    tmp_urdf.unlink()
    ok = "Successfully Parsed XML" in result.stdout
    print(("PASS" if ok else "FAIL") + ": URDF parses and frame tree is connected")
    if not ok:
        print(result.stdout, result.stderr)
    return ok


def load_home_pose():
    data = yaml.safe_load((PKG / "config" / "home_pose.yaml").read_text())
    return data["/**"]["ros__parameters"]["zeros"]


def load_joint_limits(ur_type="ur10e"):
    path = UR_DESCRIPTION_SHARE / "config" / ur_type / "joint_limits.yaml"
    data = yaml.load(path.read_text(), Loader=DegreesLoader)
    return data["joint_limits"]


def check_joint_limits():
    home_pose = load_home_pose()
    limits = load_joint_limits()
    all_ok = True
    for prefix in ("left_", "right_"):
        for joint_key, limit in limits.items():
            full_name = f"{prefix}{joint_key}"
            if full_name not in home_pose:
                continue
            value = home_pose[full_name]
            lo, hi = limit["min_position"], limit["max_position"]
            ok = lo <= value <= hi
            all_ok &= ok
            status = "PASS" if ok else "FAIL"
            print(f"  {status}: {full_name:28s} = {value:+.4f} rad  "
                  f"(limits [{lo:+.3f}, {hi:+.3f}])")
    print(("PASS" if all_ok else "FAIL") + ": home_pose respects all UR10e joint limits")
    return all_ok


def main():
    print("=== Stage 0 verification ===\n")
    ok1 = check_urdf_connectivity()
    print()
    ok2 = check_joint_limits()
    print()
    if ok1 and ok2:
        print("Stage 0 URDF baseline: ALL CHECKS PASSED")
        sys.exit(0)
    else:
        print("Stage 0 URDF baseline: CHECKS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
