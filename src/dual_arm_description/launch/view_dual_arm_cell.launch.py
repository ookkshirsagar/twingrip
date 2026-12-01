"""Stage 0 baseline: load the dual-arm cell URDF and visualize it in RViz.

Publishes robot_description from dual_arm_cell.urdf.xacro, exposes both
arms' joints via joint_state_publisher_gui for interactive verification of
joint limits and TF frames (PROJECT_SPEC.md Stage 0 / Stage 1 tasks).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ur_type_arg = DeclareLaunchArgument(
        "ur_type",
        default_value="ur10e",
        description="UR series variant used for both arms.",
    )

    xacro_file = PathJoinSubstitution(
        [FindPackageShare("dual_arm_description"), "urdf", "dual_arm_cell.urdf.xacro"]
    )
    robot_description_content = ParameterValue(
        Command(["xacro ", xacro_file, " ur_type:=", LaunchConfiguration("ur_type")]),
        value_type=str,
    )

    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description_content}],
    )

    # Explicit home pose instead of joint_state_publisher's default
    # range-centering, so the cell always starts in the same known pose.
    # Single source of truth: config/home_pose.yaml (see that file for the
    # derivation and scripts/verify_stage0.py for the joint-limit check).
    home_pose_file = PathJoinSubstitution(
        [FindPackageShare("dual_arm_description"), "config", "home_pose.yaml"]
    )

    joint_state_publisher_gui_node = Node(
        package="joint_state_publisher_gui",
        executable="joint_state_publisher_gui",
        output="screen",
        parameters=[home_pose_file],
    )

    rviz_config_file = PathJoinSubstitution(
        [FindPackageShare("dual_arm_description"), "rviz", "dual_arm_cell.rviz"]
    )
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", rviz_config_file],
        output="screen",
    )

    return LaunchDescription(
        [
            ur_type_arg,
            robot_state_publisher_node,
            joint_state_publisher_gui_node,
            rviz_node,
        ]
    )
