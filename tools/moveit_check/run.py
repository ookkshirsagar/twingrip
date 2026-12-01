#!/usr/bin/env python3
"""Host driver for the MoveIt collision checker (needs Docker, no network).

    python3 tools/moveit_check/run.py sample 20000 --output sample.json

The checker is compiled against the open-source ``moveit_core`` found in a
local ``moveit-pro-base`` image (not MoveIt Pro's own planner, which needs a
license). Images only contain it when some workspace package depends on it;
override the choice with the MOVEIT_IMAGE environment variable.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRDF = REPO / "src" / "dual_arm_base_config" / "config" / "moveit" / "dual_arm_cell.srdf"


MOVEIT_CORE = "/opt/ros/jazzy/share/moveit_core"


def find_image(containing: str | None = None) -> str:
    """A local MoveIt Pro base image, optionally one that has ``containing``."""
    if os.environ.get("MOVEIT_IMAGE"):
        return os.environ["MOVEIT_IMAGE"]
    listed = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
                            capture_output=True, text=True, check=True).stdout.split()
    images = [i for i in listed if i.startswith("moveit-pro-base:")]
    if not images:
        sys.exit("No local moveit-pro-base image. Build one with `moveit_pro build` "
                 "or set MOVEIT_IMAGE.")
    ordered = sorted(images, key=lambda i: (not i.endswith(REPO.name), i))
    for image in ordered:
        if containing is None or subprocess.run(
                ["docker", "run", "--rm", "--network", "none", "--entrypoint", "test", image, "-e", containing],
                capture_output=True).returncode == 0:
            return image
    sys.exit(f"No local moveit-pro-base image contains {containing}. Set MOVEIT_IMAGE to one that does.")


def run(mode: str, argument: str, states: str | None = None, srdf: Path = SRDF) -> dict:
    """Run the checker and return its parsed JSON output."""
    with tempfile.TemporaryDirectory() as query:
        (Path(query) / "cell.srdf").write_text(srdf.read_text())
        if states is not None:
            (Path(query) / "states.txt").write_text(states)
            argument = "/query/states.txt"
        os.chmod(query, 0o755)
        command = [
            "docker", "run", "--rm", "--network", "none",
            "-v", f"{REPO}:/repo:ro", "-v", f"{query}:/query:ro",
            "--entrypoint", "bash", find_image(MOVEIT_CORE),
            "/repo/tools/moveit_check/in_container.sh", mode, "/query/cell.srdf", argument,
        ]
        result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"moveit_check failed:\n{result.stderr[-4000:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["sample"])
    parser.add_argument("count", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(run(args.mode, str(args.count)))
    if args.output:
        args.output.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
