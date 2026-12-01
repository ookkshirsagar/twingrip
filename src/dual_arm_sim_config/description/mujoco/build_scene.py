#!/usr/bin/env python3
"""Regenerate scene.xml, the MuJoCo model MoveIt Pro's simulator runs.

    python3 src/dual_arm_sim_config/description/mujoco/build_scene.py

Run it after any change to the cell xacro, the home pose or twingrip/cell.py,
and commit the result. The model is built by twingrip/cell.py, the same code
every offline test uses, so there is nothing to keep in step by hand.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from twingrip import paths  # noqa: E402
from twingrip.cell import scene_spec  # noqa: E402


def scene_xml() -> str:
    # Serialise a spec that has not been compiled: compiling first corrupts
    # body positions in the written XML (seen with MuJoCo 3.10).
    with scene_spec() as spec:
        return spec.to_xml()


if __name__ == "__main__":
    paths.SCENE_XML.write_text(scene_xml())
    print(f"wrote {paths.SCENE_XML.relative_to(paths.REPO)}")
