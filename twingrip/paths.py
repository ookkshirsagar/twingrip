"""Locations of the files this package reads and writes."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"

DESCRIPTION = SRC / "dual_arm_description"
BASE_CONFIG = SRC / "dual_arm_base_config"
SIM_CONFIG = SRC / "dual_arm_sim_config"

CELL_XACRO = DESCRIPTION / "urdf" / "dual_arm_cell.urdf.xacro"
HOME_POSE = DESCRIPTION / "config" / "home_pose.yaml"

SRDF = BASE_CONFIG / "config" / "moveit" / "dual_arm_cell.srdf"
JOINT_LIMITS = BASE_CONFIG / "config" / "moveit" / "joint_limits.yaml"
WAYPOINTS = BASE_CONFIG / "waypoints" / "waypoints.yaml"
OBJECTIVES = BASE_CONFIG / "objectives"

MUJOCO_DIR = SIM_CONFIG / "description" / "mujoco"
MESHES = MUJOCO_DIR / "meshes"
SCENE_XML = MUJOCO_DIR / "scene.xml"

RESULTS = REPO / "results"
