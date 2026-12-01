"""MuJoCo model of the cell, built from the same xacro MoveIt Pro loads.

Every collision geometry is active. The only contacts switched off are the
structural ones (links joined by a joint, or rigidly fixed to each other),
so a wrong waypoint shows up as a contact instead of passing silently.
"""
import contextlib
import re
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import paths
from .description import (
    ALL_JOINTS, ARM_JOINTS, ARMS, JOINT_SUFFIXES, cell_pad_thickness, cell_urdf, cube_info,
    home_pose, position_bounds, structural_pairs,
)

TIMESTEP = 0.002
FRICTION_MU = 0.6

# Position-servo gains. A modelling assumption (a real UR controller is not
# published), shared by the live simulator and every offline test.
_LARGE = dict(kp=12000.0, kv=300.0, damping=100.0, armature=0.2)
_SMALL = dict(kp=2400.0, kv=60.0, damping=10.0, armature=0.05)
GAINS = dict(zip(JOINT_SUFFIXES, (_LARGE, _LARGE, _LARGE, _SMALL, _SMALL, _SMALL)))

# MoveIt Pro publishes this camera as /scene_camera/...; the resolution must
# match MuJoCo's default 640x480 offscreen buffer or hardware start-up fails.
CAMERA = dict(pos=[0, -2.6, 1.35], xyaxes=[1, 0, 0, 0, 0.181, 0.983], fovy=45, resolution=[640, 480])


@contextlib.contextmanager
def scene_spec(sensors=False, pads="box"):
    """Yield an uncompiled ``MjSpec`` of the whole cell.

    Mesh paths are relative (``meshes/...``), so the spec must be compiled or
    serialised inside the ``with`` block. ``sensors`` adds a force and a torque
    sensor per arm, measured at the centre of each pad face.
    """
    urdf = cell_urdf("free")

    def local_mesh(match):
        found = re.search(r"ur10e/(visual|collision)/([a-zA-Z0-9_]+)\.(?:dae|stl)", match.group(1))
        if not found:
            return match.group(0)
        kind, name = found.groups()
        return f'filename="meshes/{name}.{"obj" if kind == "visual" else "stl"}"'

    text = re.sub(r'filename="([^"]*)"', local_mesh, urdf)
    # discardvisual is a parse-time option, so it has to travel inside the URDF.
    text, count = re.subn(r"(<robot\b[^>]*>)",
                          r'\1<mujoco><compiler discardvisual="false"/></mujoco>', text, count=1)
    if count != 1:
        raise RuntimeError("could not find the <robot> element")

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "meshes").symlink_to(paths.MESHES)
        urdf_path = Path(tmp) / "cell.urdf"
        urdf_path.write_text(text)
        spec = mujoco.MjSpec.from_file(str(urdf_path))
        _configure(spec, urdf)
        if pads == "points":
            _point_contact_pads(spec)
        elif pads != "box":
            raise ValueError(f"unknown pad model {pads!r}")
        if sensors:
            _add_wrist_sensors(spec)
        yield spec


def _configure(spec, urdf):
    spec.modelname = "dual_arm_cell"
    spec.compiler.degree = False
    spec.compiler.fusestatic = False  # keep one body per URDF link, so contacts name links
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = TIMESTEP
    # Elliptic cone plus no-slip iterations: the default pyramidal cone reports
    # false slip on a grasp with healthy friction margin (see Stage 0.5).
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 20

    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3.0, 3.0, 0.1],
                            rgba=[0.85, 0.85, 0.85, 1.0])
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_camera(name="scene_camera", **CAMERA)
    spec.worldbody.add_site(name="scene_camera_optical_frame", pos=CAMERA["pos"], xyaxes=CAMERA["xyaxes"])

    for body in spec.bodies:
        if body.name.startswith(("left_", "right_")) and "table" not in body.name:
            body.gravcomp = 1.0  # a real UR compensates gravity internally
        if body.name == "cube_link" or body.name.endswith("_pad_link"):
            for geom in body.geoms:
                geom.friction = [FRICTION_MU, 0.005, 0.0001]

    names = {body.name for body in spec.bodies}
    for pair in structural_pairs(urdf):
        a, b = sorted(pair)
        if a in names and b in names:
            spec.add_exclude(name=f"{a}__{b}", bodyname1=a, bodyname2=b)

    home = home_pose()
    start = {j: home[arm][i] for arm in ARMS for i, j in enumerate(ARM_JOINTS[arm])}
    qpos, ctrl = [], []
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            # A free joint's qpos is the absolute world pose of its body.
            qpos += [*cube_info().rest_origin, 1.0, 0.0, 0.0, 0.0]
            continue
        arm = joint.name.split("_", 1)[0]
        index = ARM_JOINTS[arm].index(joint.name)
        lo, hi = position_bounds(arm)
        gains = GAINS[JOINT_SUFFIXES[index]]
        joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        joint.range = [lo[index], hi[index]]
        joint.damping = np.array([[gains["damping"]], [0.0], [0.0]])
        joint.armature = gains["armature"]
        kp, kv = gains["kp"], gains["kv"]
        spec.add_actuator(
            name=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=joint.name,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[kp] + [0] * 9,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -kp, -kv] + [0] * 7,
            ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE, ctrlrange=[lo[index], hi[index]],
        )
        qpos.append(start[joint.name])
        ctrl.append(start[joint.name])
    spec.add_key(name="default", qpos=qpos, ctrl=ctrl)


PAD_POINTS = 5          # contact points per pad edge
PAD_POINT_RADIUS = 0.004


def _point_contact_pads(spec):
    """Make each pad press on the cube through a grid of small spheres.

    MuJoCo's box-on-box contact points jump as two flat faces tilt, so forces
    are not a smooth function of the arm positions. A grid of spheres flush with
    the pad face behaves like a compliant surface. The pad's box keeps colliding
    with everything except the cube (and the other pad's box).
    """
    half = cube_info().half
    thickness = cell_pad_thickness()
    for geom in spec.geoms:
        geom.conaffinity = 3
    cube = spec.body("cube_link")
    for geom in cube.geoms:
        geom.conaffinity = 1
    for arm in ARMS:
        body = spec.body(f"{arm}_pad_link")
        box = next(g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX and g.contype)
        box.contype, box.conaffinity = 2, 0
        reach = np.array(box.size[:2]) - PAD_POINT_RADIUS
        for i, u in enumerate(np.linspace(-reach[0], reach[0], PAD_POINTS)):
            for j, v in enumerate(np.linspace(-reach[1], reach[1], PAD_POINTS)):
                body.add_geom(name=f"{arm}_pad_point_{i}_{j}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                              size=[PAD_POINT_RADIUS, 0, 0], pos=[u, v, thickness - PAD_POINT_RADIUS],
                              friction=[FRICTION_MU, 0.005, 0.0001], mass=0.0, group=3)


def _add_wrist_sensors(spec):
    """Six-axis sensing between each pad and the arm, in the pad face frame."""
    face = cell_pad_thickness()
    for arm in ARMS:
        name = f"{arm}_wrist_ft"
        spec.body(f"{arm}_pad_link").add_site(name=name, pos=[0, 0, face])
        for kind, suffix in ((mujoco.mjtSensor.mjSENS_FORCE, "force"),
                             (mujoco.mjtSensor.mjSENS_TORQUE, "torque")):
            spec.add_sensor(name=f"{arm}_{suffix}", type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=name)


class Cell:
    """A compiled cell with name-based access to the things the tests need.

    ``data`` is the live simulation state. Forward kinematics and Jacobians for
    hypothetical joint values use a separate scratch state, so planning queries
    can never disturb a running simulation.
    """

    def __init__(self, sensors=False, pads="box", decorate=None):
        """``decorate(spec)`` may add cosmetic elements before compiling."""
        with scene_spec(sensors, pads) as spec:
            if decorate:
                decorate(spec)
            self.model = spec.compile()
        m = self.model
        self.data = mujoco.MjData(m)
        self._scratch = mujoco.MjData(m)
        self.joint_id = {j: self._id(mujoco.mjtObj.mjOBJ_JOINT, j) for j in ALL_JOINTS}
        self.qadr = {a: [m.jnt_qposadr[self.joint_id[j]] for j in ARM_JOINTS[a]] for a in ARMS}
        self.dadr = {a: [m.jnt_dofadr[self.joint_id[j]] for j in ARM_JOINTS[a]] for a in ARMS}
        self.act = {a: [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in ARM_JOINTS[a]] for a in ARMS}
        self.contact_body = {a: self.body(f"{a}_contact_frame") for a in ARMS}
        self.pad_body = {a: self.body(f"{a}_pad_link") for a in ARMS}
        self.cube_body = self.body("cube_link")
        free = next(i for i in range(m.njnt) if m.jnt_bodyid[i] == self.cube_body)
        self.cube_qadr, self.cube_dadr = m.jnt_qposadr[free], m.jnt_dofadr[free]
        self.cube = cube_info()
        self.reset()

    def _id(self, kind, name):
        found = mujoco.mj_name2id(self.model, kind, name)
        if found < 0:
            raise KeyError(name)
        return found

    def body(self, name):
        return self._id(mujoco.mjtObj.mjOBJ_BODY, name)

    def body_name(self, body_id):
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)

    # ------------------------------------------------------------ live state
    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

    def q(self, arm):
        return self.data.qpos[self.qadr[arm]].copy()

    def qvel(self, arm):
        return self.data.qvel[self.dadr[arm]].copy()

    def command(self, arm):
        return self.data.ctrl[self.act[arm]].copy()

    def set_command(self, arm, values):
        self.data.ctrl[self.act[arm]] = values

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def save_state(self):
        """Snapshot of everything the next physics step depends on."""
        kind = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.model, kind))
        mujoco.mj_getState(self.model, self.data, state, kind)
        return state

    def load_state(self, state):
        mujoco.mj_setState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)

    def pose(self, body_id, data=None):
        data = self.data if data is None else data
        return data.xpos[body_id].copy(), Rotation.from_quat(data.xquat[body_id][[1, 2, 3, 0]])

    def pad_pose(self, arm):
        return self.pose(self.contact_body[arm])

    def cube_pose(self):
        """Pose of the cube's geometric centre."""
        origin, rotation = self.pose(self.cube_body)
        return origin + rotation.apply([0, 0, self.cube.half]), rotation

    def jacobian(self, arm, data=None):
        data = self.data if data is None else data
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, data, jacp, jacr, self.contact_body[arm])
        return np.vstack([jacp[:, self.dadr[arm]], jacr[:, self.dadr[arm]]])

    # --------------------------------------------------------- scratch state
    def scratch(self, q, cube_center=None, cube_rotation=None):
        """Place the scratch state at ``q`` ({arm: six angles}) and return it."""
        d = self._scratch
        mujoco.mj_resetDataKeyframe(self.model, d, 0)
        for arm, values in q.items():
            d.qpos[self.qadr[arm]] = values
        if cube_center is not None:
            rotation = cube_rotation or Rotation.identity()
            origin = np.asarray(cube_center) - rotation.apply([0, 0, self.cube.half])
            d.qpos[self.cube_qadr:self.cube_qadr + 3] = origin
            d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = rotation.as_quat()[[3, 0, 1, 2]]
        mujoco.mj_forward(self.model, d)
        return d

    def fk(self, arm, values):
        """Contact frame pose of one arm; positions only, which keeps IK fast."""
        d = self._scratch
        d.qpos[self.qadr[arm]] = values
        mujoco.mj_kinematics(self.model, d)
        return self.pose(self.contact_body[arm], d)
