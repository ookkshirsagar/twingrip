"""Read the robot description files that are the single source of truth."""
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from . import paths

ARMS = ("left", "right")
JOINT_SUFFIXES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
ARM_JOINTS = {arm: tuple(f"{arm}_{s}_joint" for s in JOINT_SUFFIXES) for arm in ARMS}
ALL_JOINTS = ARM_JOINTS["left"] + ARM_JOINTS["right"]


def _ros_prefix() -> Path:
    prefix = Path("/opt/ros") / os.environ.get("ROS_DISTRO", "jazzy")
    if not (prefix / "bin" / "xacro").exists():
        raise RuntimeError(
            f"xacro not found under {prefix}. Install ros-jazzy-xacro and ros-jazzy-ur-description."
        )
    return prefix


@lru_cache(maxsize=None)
def cell_urdf(cube_attachment: str = "free", hardware: str = "none") -> str:
    """Expand the cell xacro without needing a colcon build.

    A throwaway ament prefix makes ``$(find dual_arm_description)`` resolve to
    the source package in this repository.
    """
    ros = _ros_prefix()
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "share" / "ament_index" / "resource_index" / "packages"
        index.mkdir(parents=True)
        (index / "dual_arm_description").touch()
        (Path(tmp) / "share" / "dual_arm_description").symlink_to(paths.DESCRIPTION)

        env = dict(os.environ)
        ament = [tmp, *filter(None, env.get("AMENT_PREFIX_PATH", "").split(":")), str(ros)]
        env["AMENT_PREFIX_PATH"] = ":".join(ament)
        site = [str(p) for p in sorted(ros.glob("lib/python3*/site-packages"))]
        env["PYTHONPATH"] = ":".join(site + list(filter(None, [env.get("PYTHONPATH", "")])))

        result = subprocess.run(
            ["/usr/bin/python3", str(ros / "bin" / "xacro"), str(paths.CELL_XACRO),
             f"cube_attachment:={cube_attachment}", f"ros2_control_hardware:={hardware}"],
            capture_output=True, text=True, env=env,
        )
    if result.returncode != 0:
        raise RuntimeError(f"xacro failed:\n{result.stderr}")
    return result.stdout


@dataclass(frozen=True)
class CubeInfo:
    size: float
    mass: float
    rest_origin: tuple  # world position of the cube link frame (centre of its bottom face)

    @property
    def half(self) -> float:
        return self.size / 2

    @property
    def rest_center(self) -> np.ndarray:
        return np.array(self.rest_origin) + [0.0, 0.0, self.half]


@lru_cache(maxsize=None)
def cube_info() -> CubeInfo:
    root = ET.fromstring(cell_urdf("free"))
    link = next(el for el in root.findall("link") if el.get("name") == "cube_link")
    joint = next(el for el in root.findall("joint") if el.find("child").get("link") == "cube_link")
    if joint.find("parent").get("link") != "world":
        raise RuntimeError("the free cube must be parented directly to world")
    size = float(link.find("collision/geometry/box").get("size").split()[0])
    mass = float(link.find("inertial/mass").get("value"))
    origin = tuple(float(v) for v in joint.find("origin").get("xyz").split())
    return CubeInfo(size=size, mass=mass, rest_origin=origin)


@lru_cache(maxsize=None)
def cell_pad_thickness() -> float:
    """Distance from a pad link's origin to its contact face [m]."""
    root = ET.fromstring(cell_urdf("free"))
    joint = next(el for el in root.findall("joint")
                 if el.find("child").get("link") == "left_contact_frame")
    return float(joint.find("origin").get("xyz").split()[2])


def home_pose() -> dict:
    """{arm: array of six joint angles} from home_pose.yaml."""
    values = yaml.safe_load(paths.HOME_POSE.read_text())["/**"]["ros__parameters"]["zeros"]
    return {arm: np.array([values[j] for j in ARM_JOINTS[arm]]) for arm in ARMS}


class _DegreesLoader(yaml.SafeLoader):
    pass


_DegreesLoader.add_constructor(
    "!degrees", lambda loader, node: float(np.radians(float(loader.construct_scalar(node))))
)


@lru_cache(maxsize=None)
def joint_limits() -> dict:
    """{joint name: limits dict} exactly as MoveIt Pro loads them."""
    return yaml.load(paths.JOINT_LIMITS.read_text(), Loader=_DegreesLoader)["joint_limits"]


def position_bounds(arm: str):
    limits = joint_limits()
    lo = np.array([limits[j]["min_position"] for j in ARM_JOINTS[arm]])
    hi = np.array([limits[j]["max_position"] for j in ARM_JOINTS[arm]])
    return lo, hi


def structural_pairs(urdf: str) -> dict:
    """Link pairs whose contact is fixed by the kinematic tree, not by motion.

    ``Adjacent``: the two collision links are joined by one joint, possibly
    through frames that carry no geometry. ``Rigid``: no moving joint lies
    between them, so their distance never changes.
    """
    root = ET.fromstring(urdf)
    has_geometry = {el.get("name") for el in root.findall("link") if el.find("collision") is not None}
    parent_of = {
        j.find("child").get("link"): (j.find("parent").get("link"), j.get("type"))
        for j in root.findall("joint")
    }

    def chain(link):
        out = [(link, None)]
        while link in parent_of:
            link, kind = parent_of[link]
            out.append((link, kind))
        return out

    pairs = {}
    links = sorted(has_geometry)
    for i, a in enumerate(links):
        for b in links[i + 1:]:
            up_a, up_b = chain(a), chain(b)
            names_b = [n for n, _ in up_b]
            common = next(n for n, _ in up_a if n in names_b)
            ia = [n for n, _ in up_a].index(common)
            ib = names_b.index(common)
            joints = [k for _, k in up_a[1:ia + 1]] + [k for _, k in up_b[1:ib + 1]]
            between = [n for n, _ in up_a[1:ia + 1]] + [n for n, _ in up_b[1:ib]]
            between = [n for n in between if n not in (a, b)]
            moving = [k for k in joints if k != "fixed"]
            if not moving:
                pairs[frozenset((a, b))] = "Rigid"
            elif (len(moving) == 1 and moving[0] != "floating"
                    and not any(n in has_geometry for n in between)):
                pairs[frozenset((a, b))] = "Adjacent"
    return pairs
