#!/usr/bin/env python3
"""Publish the pose of objects on floating joints, here the cube, for display.

Reads each floating joint's pose from TF and publishes it on
/multi_dof_joint_states for MoveIt Pro's 3D view. Each published value V is
chosen so that V * (the joint's URDF origin) equals the pose in TF.
"""
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import MultiDOFJointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

RATE_HZ = 30.0


# Quaternions are (x, y, z, w).
def multiply(a, b) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def conjugate(q) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def rotate(q, vector) -> np.ndarray:
    return multiply(multiply(q, [*vector, 0.0]), conjugate(q))[:3]


def quaternion_from_rpy(roll, pitch, yaw) -> np.ndarray:
    """URDF convention: roll, pitch, yaw about the fixed X, Y and Z axes."""
    about = [np.array([*(np.sin(angle / 2) * axis), np.cos(angle / 2)])
             for angle, axis in zip((roll, pitch, yaw), np.eye(3))]
    return multiply(about[2], multiply(about[1], about[0]))


def floating_joints(urdf: str) -> list:
    """(name, parent, child, origin position, origin quaternion) of each one."""
    found = []
    for joint in ET.fromstring(urdf).findall("joint"):
        if joint.get("type") != "floating":
            continue
        origin = joint.find("origin")
        attributes = {} if origin is None else origin.attrib
        xyz, rpy = ([float(v) for v in attributes.get(key, "0 0 0").split()] for key in ("xyz", "rpy"))
        found.append((joint.get("name"), joint.find("parent").get("link"),
                      joint.find("child").get("link"), np.array(xyz), quaternion_from_rpy(*rpy)))
    return found


def viewer_value(position, quaternion, origin_position, origin_quaternion) -> tuple:
    """(position, quaternion) V such that V * origin is the given pose."""
    turn = multiply(quaternion, conjugate(origin_quaternion))
    return np.asarray(position) - rotate(turn, origin_position), turn


class FreeJointView(Node):
    def __init__(self):
        super().__init__("free_joint_view")
        self.joints = []
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(MultiDOFJointState, "/multi_dof_joint_states", 1)
        self.create_subscription(
            String, "/robot_description", self._on_description,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(1.0 / RATE_HZ, self._publish)

    def _on_description(self, message):
        self.joints = floating_joints(message.data)

    def _publish(self):
        state = MultiDOFJointState()
        for name, parent, child, origin_position, origin_quaternion in self.joints:
            try:
                found = self.tf_buffer.lookup_transform(parent, child, Time())
            except TransformException:
                continue  # the simulator has not reported this object yet
            t, r = found.transform.translation, found.transform.rotation
            position, turn = viewer_value([t.x, t.y, t.z], [r.x, r.y, r.z, r.w],
                                          origin_position, origin_quaternion)
            value = found.transform
            value.translation.x, value.translation.y, value.translation.z = map(float, position)
            value.rotation.x, value.rotation.y, value.rotation.z, value.rotation.w = map(float, turn)
            state.header.stamp, state.header.frame_id = found.header.stamp, parent
            state.joint_names.append(name)
            state.transforms.append(value)
        if state.joint_names:
            self.publisher.publish(state)


def main():
    rclpy.init()
    try:
        rclpy.spin(FreeJointView())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
