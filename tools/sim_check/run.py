#!/usr/bin/env python3
"""Check the simulator stack end to end inside Docker, with no network.

    python3 tools/sim_check/run.py

Builds the workspace in a throwaway container, starts picknik_mujoco_ros and
the controllers, then plays the Objectives' moves. This needs a local
moveit-pro-base image from a licensed MoveIt Pro install. It does not start the
planner or UI, so it does not replace running the Objectives in MoveIt Pro.
Output goes to results/sim_check/.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "moveit_check"))
from run import REPO, find_image  # noqa: E402

OUT = REPO / "results" / "sim_check"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").unlink(missing_ok=True)
    result = subprocess.run([
        "docker", "run", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{REPO}:/repo:ro", "-v", f"{OUT}:/out", "--entrypoint", "bash", find_image(),
        "/repo/tools/sim_check/in_container.sh",
    ], timeout=600)
    report = OUT / "report.json"
    if result.returncode != 0 or not report.exists():
        sys.exit("sim_check did not finish; see results/sim_check/stack.log")
    data = json.loads(report.read_text())
    runs = {name: entry for name, entry in data.items() if isinstance(entry, dict)}
    for name, entry in runs.items():
        failed = [check for check, passed in entry["checks"].items() if not passed]
        print(f"{'PASS' if entry['passed'] else 'FAIL'}  {name}" + (f"  failed: {failed}" if failed else ""))
    # lift_waypoint is only a comparison; the Objectives rely on the rest.
    sys.exit(0 if all(runs[n]["passed"] for n in ("view_formula", "lift_measured", "left_reach")) else 1)


if __name__ == "__main__":
    main()
