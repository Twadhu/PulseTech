"""Short owned-process Gazebo smoke test; verifies changing measured joint position."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class Receiver(Node):
    def __init__(self) -> None:
        super().__init__("machinepulse_smoke")
        self.rows = []
        self.create_subscription(String, "/machinepulse/telemetry", self.receive, 10)

    def receive(self, message: String) -> None:
        row = json.loads(message.data)
        if row.get("gazebo_joint_position_rad") is not None:
            self.rows.append(row)


def main() -> int:
    launch = subprocess.Popen(("ros2", "launch", "machinepulse_ros", "drive.launch.py"), start_new_session=True)
    rclpy.init()
    receiver = Receiver()
    try:
        end = time.monotonic() + 20
        while time.monotonic() < end and len(receiver.rows) < 8:
            rclpy.spin_once(receiver, timeout_sec=0.2)
        if len(receiver.rows) < 2:
            print("FAIL: no actual Gazebo joint telemetry", file=sys.stderr)
            return 1
        movement = abs(receiver.rows[-1]["gazebo_joint_position_rad"] - receiver.rows[0]["gazebo_joint_position_rad"])
        if movement <= 0.01:
            print("FAIL: joint position did not change", file=sys.stderr)
            return 1
        print(json.dumps({"result": "passed", "telemetry_messages": len(receiver.rows), "joint_movement_rad": movement, "source": receiver.rows[-1]["source"]}, indent=2))
        return 0
    finally:
        receiver.destroy_node()
        rclpy.shutdown()
        os.killpg(launch.pid, signal.SIGTERM)
        try:
            launch.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGKILL)


if __name__ == "__main__":
    raise SystemExit(main())
