"""The simulator half of the MoveIt Pro stack, started the way MoveIt Pro does it.

robot_state_publisher, controller_manager with picknik_mujoco_ros, the
trajectory controllers listed in dual_arm_base_config/config/config.yaml and
the sim config's extra launch file. No MoveIt Pro agent, planner, UI or
teleoperation controllers.
"""
from pathlib import Path

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    base = Path(get_package_share_directory("dual_arm_base_config"))
    sim = Path(get_package_share_directory("dual_arm_sim_config"))
    base_config = yaml.safe_load((base / "config" / "config.yaml").read_text())
    sim_config = yaml.safe_load((sim / "config" / "config.yaml").read_text())

    robot = sim_config["hardware"]["robot_description"]
    arguments = {key: str(value) for item in robot["urdf_params"] for key, value in item.items()}
    urdf = xacro.process_file(
        str(Path(get_package_share_directory(robot["urdf"]["package"])) / robot["urdf"]["path"]),
        mappings=arguments,
    ).toxml()
    srdf = (base / "config" / "moveit" / "dual_arm_cell.srdf").read_text()
    control = base_config["ros2_control"]

    actions = [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}], output="screen"),
        Node(package="controller_manager", executable="ros2_control_node",
             parameters=[{"robot_description_semantic": srdf},
                         str(base / control["config"]["path"]),
                         {"use_sim_time": False}],
             remappings=[("~/robot_description", "/robot_description")], output="screen"),
    ]
    # The teleoperation controllers need parameters only the MoveIt Pro agent
    # provides, so they are left out here.
    spawns = [(name, []) for name in control["controllers_active_at_startup"]]
    spawns += [(name, ["--inactive"]) for name in control["controllers_inactive_at_startup"]
               if "velocity" not in name]
    # The sim config's own extra nodes, which MoveIt Pro starts in its agent.
    extra = sim_config["hardware"]["additional_agent_launch_file"]
    actions.append(IncludeLaunchDescription(AnyLaunchDescriptionSource(
        str(Path(get_package_share_directory(extra["package"])) / extra["path"]))))
    # One spawner at a time keeps the log readable and the order fixed.
    command = " && ".join(
        f"ros2 run controller_manager spawner --controller-manager-timeout 60 {' '.join(flags)} {name}"
        for name, flags in spawns)
    actions.append(ExecuteProcess(cmd=["bash", "-c", command + " && echo SPAWNED-ALL"], output="screen"))
    return LaunchDescription(actions)
