#!/usr/bin/env python3
"""TF-based FK oracle for Stage 1 kinematic validation.

Runs under the HOST's system Python (ROS 2 sourced) -- deliberately a
SEPARATE process/interpreter from kinematics_validation.py, which runs
under the `mujoco` venv. The venv has no rclpy (created without
--system-site-packages, per this project's established convention of
avoiding system-wide pip installs); the host ROS environment has no
`mujoco`. Rather than fight either environment, kinematics_validation.py
shells out to this script for the TF half of the cross-check -- so FK is
genuinely computed by two independent codebases (Orocos KDL under
robot_state_publisher/tf2, vs MuJoCo's own compiled model), not two
different code paths that both secretly bottom out in the same library.

Usage:
    source /opt/ros/jazzy/setup.bash
    python3 tf_fk_probe.py <configs.json> <output.json>

configs.json: list of {"left_<joint>_joint": value, ...} dicts (right arm
joints, if present, are included verbatim in the published JointState too).
output.json: same list, each entry augmented with "position" [x,y,z] and
"quaternion" [x,y,z,w] for left_base_link -> left_contact_frame.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from twingrip.description import cell_urdf  # noqa: E402


class FkProbeNode(Node):
    def __init__(self, urdf_string):
        super().__init__("stage1_fk_probe")
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._urdf = urdf_string

    def publish_and_lookup(self, joint_positions, settle_spins=15):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(joint_positions.keys())
        msg.position = list(joint_positions.values())
        for _ in range(settle_spins):
            self.joint_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(0.02)
        try:
            tf = self.tf_buffer.lookup_transform(
                "left_base_link", "left_contact_frame", Time()
            )
        except Exception as e:
            return None, str(e)
        t = tf.transform.translation
        q = tf.transform.rotation
        return {"position": [t.x, t.y, t.z], "quaternion": [q.x, q.y, q.z, q.w]}, None


def main():
    configs_path, output_path = sys.argv[1], sys.argv[2]
    configs = json.loads(Path(configs_path).read_text())

    urdf_string = cell_urdf("fixed")

    # Passing the URDF as a `-p robot_description:=<xml>` CLI arg is fragile:
    # confirmed empirically that rcl's argument parser mis-tokenizes a
    # large multi-line XML string passed this way (silently truncates and
    # aborts with an obscure rclcpp::exceptions::RCLInvalidROSArgsError,
    # not a clean "invalid XML" error). A --params-file with a YAML block
    # scalar handles embedded newlines/quotes/angle-brackets cleanly.
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(
            {"/**": {"ros__parameters": {"robot_description": urdf_string}}}, f
        )
        params_file = f.name

    rsp_proc = subprocess.Popen(
        [
            "ros2", "run", "robot_state_publisher", "robot_state_publisher",
            "--ros-args", "--params-file", params_file,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(2.0)  # let robot_state_publisher come up and latch robot_description

    rclpy.init()
    node = FkProbeNode(urdf_string)
    results = []
    try:
        for cfg in configs:
            pose, err = node.publish_and_lookup(cfg)
            entry = dict(cfg)
            if pose is not None:
                entry.update(pose)
            else:
                entry["error"] = err
            results.append(entry)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        rsp_proc.terminate()
        rsp_proc.wait(timeout=5)
        Path(params_file).unlink(missing_ok=True)

    Path(output_path).write_text(json.dumps(results, indent=2))
    n_ok = sum(1 for r in results if "position" in r)
    print(f"tf_fk_probe: {n_ok}/{len(results)} configs resolved, wrote {output_path}")


if __name__ == "__main__":
    main()
