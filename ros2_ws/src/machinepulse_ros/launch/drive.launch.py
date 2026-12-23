"""Isolated ROS 2 Jazzy / Gazebo Harmonic electric-drive simulation."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description() -> LaunchDescription:
    share = Path(get_package_share_directory("machinepulse_ros"))
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "74"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        ExecuteProcess(cmd=["gz", "sim", "-r", "-v", "3", str(share / "worlds" / "electric_drive.sdf")], output="screen"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="machinepulse_bridge", arguments=[
            "/machinepulse/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
            "/machinepulse/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
        ], output="screen"),
        Node(package="machinepulse_ros", executable="drive_node", output="screen"),
    ])
