#!/usr/bin/env python3
"""Drive the running simulator the way the Objectives do, and watch the cube.

Runs inside the container, next to stack.launch.py. Each move is a joint-space
trajectory sent to the same controller action the Objectives use. Planned moves
are replaced by straight joint interpolation (no planner runs here).

"measured" starts each straight move from the measured joints, which is what
MoveIt Pro's shipped "Interpolate to Joint State" does, so it is the behaviour
the Objectives rely on. "waypoint" starts from the previous waypoint (the
commanded joints) and is run for comparison.

Every state the simulator publishes is re-examined for contacts: only the pads
may touch the cube, and only the cube may touch the central table.

MoveIt's planning scene places the cube from the robot description and TF, so
after each move the cube position in TF is compared with the simulator's, and TF
must give the cube exactly one parent.

The cube pose published for display on /multi_dof_joint_states is also compared
with the simulator's, as value * joint origin. MoveIt Pro itself is not run.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers, SwitchController
from moveit_studio_internal_msgs.msg import MujocoQpos
from moveit_studio_internal_msgs.srv import ResetMujocoKeyframe
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, JointState, MultiDOFJointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/out")
ARM_CONTROLLERS = ("left_arm_controller", "right_arm_controller", "dual_arm_controller")
PLANNED_S, STRAIGHT_S, RATE = 3.0, 2.0, 100


class Driver(Node):
    def __init__(self):
        super().__init__("sim_check_driver")
        share = Path(get_package_share_directory("dual_arm_sim_config"))
        model = mujoco.MjModel.from_xml_path(str(share / "description" / "mujoco" / "scene.xml"))
        cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube_link")
        free = next(i for i in range(model.njnt) if model.jnt_bodyid[i] == cube)
        self.cube_qadr = int(model.jnt_qposadr[free])
        self.joint_state_names, self.multi_dof, self.description = set(), {}, None
        self.model, self.data = model, mujoco.MjData(model)

        base = Path(get_package_share_directory("dual_arm_base_config"))
        entries = yaml.safe_load((base / "waypoints" / "waypoints.yaml").read_text())
        self.waypoints = {e["name"]: dict(zip(e["joint_state"]["name"], e["joint_state"]["position"]))
                          for e in entries}

        self.joints, self.cube, self.states, self.image = {}, [], [], None
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.create_subscription(MultiDOFJointState, "/multi_dof_joint_states", self._on_multi_dof, 10)
        self.create_subscription(String, "/robot_description",
                                 lambda m: setattr(self, "description", m.data), latched)
        self.create_subscription(MujocoQpos, "/mujoco/qpos_stamped", self._on_qpos, latched)
        self.cube_parents, self.cube_pinned = set(), False
        self.create_subscription(TFMessage, "/tf", self._on_tf, 100)
        self.create_subscription(TFMessage, "/tf_static", self._on_static_tf,
                                 QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(Image, "/scene_camera/color", self._on_image, qos_profile_sensor_data)
        self.actions = {c: ActionClient(self, FollowJointTrajectory, f"/{c}/follow_joint_trajectory")
                        for c in ARM_CONTROLLERS}
        self.list_client = self.create_client(ListControllers, "/controller_manager/list_controllers")
        self.switch_client = self.create_client(SwitchController, "/controller_manager/switch_controller")
        self.reset_client = self.create_client(ResetMujocoKeyframe, "/mujoco_system/reset_keyframe")

    def _on_joints(self, message):
        self.joints = dict(zip(message.name, message.position))
        self.joint_state_names |= set(message.name)

    def _on_multi_dof(self, message):
        self.multi_dof.update(zip(message.joint_names, message.transforms))

    def drawn_cube_error(self):
        """(mm, degrees) between the cube as the 3D view would draw it and the simulator's."""
        self.spin_for(0.3)
        joint = next(j for j in ET.fromstring(self.description).findall("joint")
                     if j.get("name") == "cube_joint")
        origin = np.array([float(v) for v in joint.find("origin").get("xyz").split()])
        if joint.find("origin").get("rpy").split() != ["0", "0", "0"]:
            raise RuntimeError("this check assumes the cube joint origin is not rotated")
        value = self.multi_dof["cube_joint"]
        t, r = value.translation, value.rotation
        quat = np.array([r.w, r.x, r.y, r.z])
        position, turn = np.zeros(3), np.zeros(4)
        mujoco.mju_mulPose(position, turn, np.array([t.x, t.y, t.z]), quat,
                           origin, np.array([1.0, 0.0, 0.0, 0.0]))
        truth = self.states[-1][self.cube_qadr:self.cube_qadr + 7]
        angle = 2 * np.arccos(min(1.0, abs(float(np.dot(turn, truth[3:] / np.linalg.norm(truth[3:]))))))
        return float(np.linalg.norm(position - truth[:3]) * 1000), float(np.degrees(angle))

    def _on_qpos(self, message):
        a = self.cube_qadr
        self.cube.append((message.sim_time, *message.qpos[a:a + 3]))
        self.states.append(np.array(message.qpos))

    def _on_tf(self, message):
        self.cube_parents |= {t.header.frame_id for t in message.transforms if t.child_frame_id == "cube_link"}

    def _on_static_tf(self, message):
        self.cube_pinned |= any(t.child_frame_id == "cube_link" for t in message.transforms)
        self._on_tf(message)

    def tf_cube_error_mm(self):
        """Distance between the cube in TF (world to cube_link) and in the simulator."""
        self.spin_for(0.3)
        t = self.tf_buffer.lookup_transform("world", "cube_link", Time()).transform.translation
        return float(np.linalg.norm(np.array([t.x, t.y, t.z]) - np.array(self.cube[-1][1:])) * 1000)

    def tf_error_mm(self, frame, expected):
        t = self.tf_buffer.lookup_transform("world", frame, Time()).transform.translation
        return float(np.linalg.norm(np.array([t.x, t.y, t.z]) - expected) * 1000)

    def cell_frame_errors_mm(self):
        """TF of things that must not move with the cube: an arm frame and the camera."""
        self.spin_for(0.3)
        self.data.qpos[:] = self.states[-1]
        mujoco.mj_forward(self.model, self.data)
        pad = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_contact_frame")
        camera = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "scene_camera_optical_frame")
        return {"left_contact_frame": self.tf_error_mm("left_contact_frame", self.data.xpos[pad]),
                "scene_camera_optical_frame": self.tf_error_mm("scene_camera_optical_frame",
                                                              self.data.site_xpos[camera])}

    def contacts(self, qpos):
        """{frozenset of body names: penetration [m]} for one simulator state."""
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        found = {}
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist <= 0:
                pair = frozenset(
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[g])
                    for g in (contact.geom1, contact.geom2))
                found[pair] = max(float(-contact.dist), found.get(pair, 0.0))
        return found

    def _on_image(self, message):
        self.image = message

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def wait(self, future, timeout=60.0):
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            raise TimeoutError("no answer from the simulator stack")
        return future.result()

    def call(self, client, request):
        if not client.wait_for_service(timeout_sec=60.0):
            raise TimeoutError(f"service {client.srv_name} not available")
        return self.wait(client.call_async(request))

    def activate(self, controller):
        states = {c.name: c.state for c in self.call(self.list_client, ListControllers.Request()).controller}
        if states.get(controller) == "active":
            return
        request = SwitchController.Request()
        request.activate_controllers = [controller]
        others = ["left_arm_controller", "right_arm_controller"] if controller == "dual_arm_controller" \
            else ["dual_arm_controller"]
        request.deactivate_controllers = [c for c in others if states.get(c) == "active"]
        request.strictness = SwitchController.Request.STRICT
        if not self.call(self.switch_client, request).ok:
            raise RuntimeError(f"could not activate {controller}")

    def move(self, controller, names, start, goal, seconds):
        """Quintic joint trajectory from ``start`` to ``goal``; True if it succeeded."""
        self.activate(controller)
        trajectory = JointTrajectory(joint_names=names)
        count = int(seconds * RATE)
        delta = goal - start
        for k in range(count + 1):
            s = k / count
            point = JointTrajectoryPoint()
            point.positions = (start + delta * (10 * s**3 - 15 * s**4 + 6 * s**5)).tolist()
            point.velocities = (delta * (30 * s**2 - 60 * s**3 + 30 * s**4) / seconds).tolist()
            point.accelerations = (delta * (60 * s - 180 * s**2 + 120 * s**3) / seconds**2).tolist()
            t = k / RATE
            point.time_from_start.sec = int(t)
            point.time_from_start.nanosec = int(round((t - int(t)) * 1e9))
            trajectory.points.append(point)
        client = self.actions[controller]
        if not client.wait_for_server(timeout_sec=30.0):
            raise TimeoutError(f"{controller} action server not available")
        handle = self.wait(client.send_goal_async(FollowJointTrajectory.Goal(trajectory=trajectory)))
        if not handle.accepted:
            return False
        return self.wait(handle.get_result_async()).result.error_code == 0

    def vector(self, waypoint, names):
        return np.array([self.waypoints[waypoint][n] for n in names])

    def measured(self, names):
        return np.array([self.joints[n] for n in names])

    def error_deg(self, waypoint, names):
        return float(np.degrees(np.abs(self.measured(names) - self.vector(waypoint, names)).max()))

    def reset(self):
        self.call(self.reset_client, ResetMujocoKeyframe.Request(keyframe_name="default"))
        self.spin_for(2.0)


def lift_cycle(node, start_mode):
    """The "Grasp And Lift Cube" Objective."""
    names = list(node.waypoints["Cell Home"])
    node.reset()
    rest = np.array(node.cube[-1][1:])
    steps = (  # target, planned?, hold afterwards [s]
        ("Grasp Standoff", True, 0.0), ("Grasp Contact", False, 1.0), ("Grasp Lifted", False, 3.0),
        ("Grasp Contact", False, 1.0), ("Grasp Standoff", False, 0.0), ("Cell Home", True, 1.0),
    )
    previous, log, picture = "Cell Home", [], None
    pads = [frozenset((f"{arm}_pad_link", "cube_link")) for arm in ("left", "right")]
    table = frozenset(("central_table_link", "cube_link"))
    forbidden, deepest_pad, airborne_grip = {}, 0.0, []
    for index, (target, planned, hold) in enumerate(steps):
        node.cube.clear()
        node.states.clear()
        from_waypoint = start_mode == "waypoint" and not planned
        start = node.vector(previous, names) if from_waypoint else node.measured(names)
        ok = node.move("dual_arm_controller", names, start, node.vector(target, names),
                       PLANNED_S if planned else STRAIGHT_S)
        node.spin_for(hold)
        if target == "Grasp Lifted":
            picture = node.image
        samples = np.array(node.cube)
        for sample, qpos in zip(samples, list(node.states)):
            touching = node.contacts(qpos)
            for pair, depth in touching.items():
                limit = 0.004 if pair in pads else 0.002 if pair == table else 0.0
                if depth > limit:
                    name = " + ".join(sorted(pair))
                    forbidden[name] = max(depth * 1000, forbidden.get(name, 0.0))
            deepest_pad = max([deepest_pad] + [touching.get(p, 0.0) for p in pads])
            if sample[3] - rest[2] > 0.002:  # the cube is off the table
                airborne_grip.append(min(touching.get(p, 0.0) for p in pads))
        # Downward speed over 0.1 s windows: a dropped cube is far faster than any commanded lowering.
        fall = 0.0
        if len(samples) > 1:
            later = np.searchsorted(samples[:, 0], samples[:, 0] + 0.1)
            valid = later < len(samples)
            if valid.any():
                a, b = samples[valid], samples[later[valid]]
                fall = float(np.max((a[:, 3] - b[:, 3]) / (b[:, 0] - a[:, 0])))
        log.append({
            "to": target, "succeeded": ok, "samples": len(samples),
            "joint_error_deg": node.error_deg(target, names),
            "cube_rise_end_mm": float((samples[-1, 3] - rest[2]) * 1000),
            "cube_rise_min_mm": float((samples[:, 3].min() - rest[2]) * 1000),
            "cube_max_fall_speed_m_s": fall,
            "tf_cube_error_mm": node.tf_cube_error_mm(),
            "tf_cell_frame_errors_mm": node.cell_frame_errors_mm(),
            "drawn_cube_error_mm_deg": node.drawn_cube_error(),
        })
        previous = target
    end = np.array(node.cube[-1][1:])
    lifted = log[2]
    checks = {
        "all_moves_succeeded": all(s["succeeded"] for s in log),
        "cube_lifted": lifted["cube_rise_end_mm"] > 70.0,
        "cube_never_dropped": max(s["cube_max_fall_speed_m_s"] for s in log) < 0.2,
        "cube_placed_back": float(np.linalg.norm(end - rest)) < 0.01,
        "arms_back_home": log[-1]["joint_error_deg"] < 1.0,
        "no_forbidden_contact": not forbidden,
        "both_pads_touch_while_airborne": bool(airborne_grip) and min(airborne_grip) > 0.0,
        "tf_shows_the_cube_where_it_is": max(s["tf_cube_error_mm"] for s in log) < 5.0,
        "cube_has_one_tf_parent": len(node.cube_parents) == 1,
        "no_static_transform_pins_the_cube": not node.cube_pinned,
        "arm_and_camera_frames_still_right": max(
            e for s in log for e in s["tf_cell_frame_errors_mm"].values()) < 2.0,
        "view_gets_no_single_value_for_the_cube": "cube_joint" not in node.joint_state_names,
        "view_gets_all_arm_joints": set(node.waypoints["Cell Home"]) <= node.joint_state_names,
        "view_draws_the_cube_where_it_is": max(s["drawn_cube_error_mm_deg"][0] for s in log) < 5.0
        and max(s["drawn_cube_error_mm_deg"][1] for s in log) < 1.0,
    }
    return {"checks": checks, "passed": all(checks.values()), "moves": log,
            "cube_tf_parents": sorted(node.cube_parents),
            "placement_error_mm": float(np.linalg.norm(end - rest) * 1000),
            "forbidden_contacts_mm": forbidden,
            "pad_penetration_mm": {"deepest": deepest_pad * 1000,
                                   "shallowest_while_airborne": min(airborne_grip, default=0.0) * 1000},
            }, picture


def view_formula():
    """Random, tilted poses and origins through the node's own conversion, checked with MuJoCo."""
    path = Path(get_package_prefix("dual_arm_sim_config")) / "lib" / "dual_arm_sim_config" / "free_joint_view.py"
    spec = importlib.util.spec_from_file_location("free_joint_view", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng, worst = np.random.default_rng(0), 0.0
    for _ in range(200):
        position, origin = rng.uniform(-2, 2, 3), rng.uniform(-2, 2, 3)
        quaternion = rng.normal(size=4)
        quaternion /= np.linalg.norm(quaternion)
        rpy = rng.uniform(-3, 3, 3)
        origin_q = module.quaternion_from_rpy(*rpy)
        expected_q = np.zeros(4)
        mujoco.mju_euler2Quat(expected_q, rpy, "XYZ")  # capitals: fixed axes, as in URDF
        worst = max(worst, 1.0 - abs(float(np.dot(origin_q[[3, 0, 1, 2]], expected_q))))
        value, turn = module.viewer_value(position, quaternion, origin, origin_q)
        drawn, drawn_q = np.zeros(3), np.zeros(4)
        mujoco.mju_mulPose(drawn, drawn_q, value, turn[[3, 0, 1, 2]], origin, origin_q[[3, 0, 1, 2]])
        worst = max(worst, float(np.abs(drawn - position).max()),
                    1.0 - abs(float(np.dot(drawn_q, quaternion[[3, 0, 1, 2]]))))
    checks = {"conversion_reproduces_random_poses": worst < 1e-9}
    return {"checks": checks, "passed": all(checks.values()), "worst_error": worst}


def left_reach(node):
    """The "Left Arm Reach Cube" Objective: one arm, on its own controller."""
    node.reset()
    names = [n for n in node.waypoints["Cell Home"] if n.startswith("left_")]
    route = ("Cell Home", "Left Reach Standoff", "Left Reach Near", "Left Reach Standoff", "Cell Home")
    rest = np.array(node.cube[-1][1:])
    log, forbidden = [], set()
    table = frozenset(("central_table_link", "cube_link"))
    for previous, target in zip(route, route[1:]):
        node.states.clear()
        ok = node.move("left_arm_controller", names, node.measured(names),
                       node.vector(target, names), STRAIGHT_S)
        node.spin_for(0.5)
        for qpos in list(node.states):
            forbidden |= {" + ".join(sorted(p)) for p in node.contacts(qpos) if p != table}
        log.append({"to": target, "succeeded": ok, "joint_error_deg": node.error_deg(target, names)})
    moved = float(np.linalg.norm(np.array(node.cube[-1][1:]) - rest) * 1000)
    checks = {"all_moves_succeeded": all(s["succeeded"] for s in log),
              "arm_reached_every_waypoint": max(s["joint_error_deg"] for s in log) < 1.0,
              "cube_untouched": moved < 1.0,
              "no_forbidden_contact": not forbidden}
    return {"checks": checks, "passed": all(checks.values()), "moves": log, "cube_moved_mm": moved,
            "forbidden_contacts": sorted(forbidden)}


def main():
    rclpy.init()
    node = Driver()
    deadline = time.monotonic() + 90
    while not (node.joints and node.cube and node.image and node.multi_dof and node.description):
        node.spin_for(0.5)
        if time.monotonic() > deadline:
            raise TimeoutError(f"joints={bool(node.joints)} cube={bool(node.cube)} camera={bool(node.image)} "
                               f"free_joints={bool(node.multi_dof)} description={bool(node.description)}")
    report = {"mujoco": mujoco.__version__, "view_formula": view_formula()}
    print("view_formula", json.dumps(report["view_formula"]["checks"]), flush=True)
    for mode in ("measured", "waypoint"):
        report[f"lift_{mode}"], picture = lift_cycle(node, mode)
        if picture is not None:
            import PIL.Image
            pixels = np.frombuffer(bytes(picture.data), np.uint8).reshape(picture.height, picture.width, -1)
            PIL.Image.fromarray(pixels[..., :3]).save(OUT / f"camera_lifted_{mode}.png")
            report[f"lift_{mode}"]["camera_encoding"] = picture.encoding
        print(mode, json.dumps(report[f"lift_{mode}"]["checks"]), flush=True)
    node.activate("left_arm_controller")
    node.activate("right_arm_controller")
    report["left_reach"] = left_reach(node)
    print("left_reach", json.dumps(report["left_reach"]["checks"]), flush=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
