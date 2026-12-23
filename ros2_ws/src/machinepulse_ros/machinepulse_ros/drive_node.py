"""Bridge measured Gazebo joint motion to the Python electric-drive signal model."""

from __future__ import annotations

import json
import math

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String

from machinepulse import MachinePulseEdge, MotorSample
from machinepulse.models import MotorModel


class MachinePulseDriveNode(Node):
    def __init__(self) -> None:
        super().__init__("drive", namespace="/machinepulse")
        self.declare_parameter("scenario", "normal")
        self.declare_parameter("seed", 1)
        self.scenario = self.get_parameter("scenario").value
        self.seed = int(self.get_parameter("seed").value)
        self.model = MotorModel()
        self.edge = MachinePulseEdge(seed=self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.command = self.create_publisher(Float64, "cmd_vel", 10)
        self.telemetry = self.create_publisher(String, "telemetry", 10)
        self.create_subscription(JointState, "joint_states", self.joint_state, 10)
        self.create_subscription(Bool, "emergency_stop", self.emergency_stop, 10)
        self.create_subscription(Bool, "pause", self.pause, 10)
        self.create_subscription(Bool, "reset", self.reset, 10)
        self.latest_speed: float | None = None
        self.latest_position: float | None = None
        self.temperature_c = 25.0
        self.paused = False
        self.started = self.get_clock().now()
        self.timer = self.create_timer(0.1, self.step)
        self.get_logger().info("MachinePulse simulation-only drive started; electrical, thermal and vibration signals are Python-generated")

    def elapsed_s(self) -> float:
        return float((self.get_clock().now() - self.started).nanoseconds) / 1e9

    def joint_state(self, message: JointState) -> None:
        if message.velocity:
            self.latest_speed = float(message.velocity[0])
        if message.position:
            self.latest_position = float(message.position[0])

    def emergency_stop(self, message: Bool) -> None:
        if message.data:
            self.edge.emergency_stop()
        else:
            self.edge.clear_emergency_stop(self.elapsed_s(), confirmed=True)

    def pause(self, message: Bool) -> None:
        self.paused = bool(message.data)

    def reset(self, message: Bool) -> None:
        if message.data:
            self.edge.reset(self.elapsed_s(), emergency_cleared=True)
            self.started = self.get_clock().now()
            self.latest_speed = self.latest_position = None
            self.temperature_c = 25.0

    def step(self) -> None:
        if self.paused:
            return
        t = self.elapsed_s()
        active = t >= 2.0
        ramp = min(1.0, max(0.0, (t - 2.0) / 2.0)) if active else 0.0
        requested = 60.0
        applied = 0.0 if self.edge._emergency_stop else requested
        if self.scenario == "reduced_actuator" and active:
            applied *= 1.0 - 0.45 * ramp
        if self.scenario == "command_mismatch" and active:
            applied *= 1.0 - 0.45 * ramp
        self.command.publish(Float64(data=float(applied)))
        if self.latest_speed is None:
            return
        load = 0.20 + (0.25 * (0.5 + 0.5 * math.sin(1.5 * t)) if self.scenario == "changing_load" else 0.0)
        extra = 0.45 * ramp if self.scenario == "mechanical_resistance" else 0.0
        voltage = self.model.command_voltage(applied, load)
        current = (voltage - self.model.parameters.back_emf_vs * self.latest_speed) / self.model.parameters.resistance_ohm
        self.temperature_c += 0.1 * (0.0015 * current * current - 0.06 * (self.temperature_c - 25.0) + (1.2 * ramp if self.scenario == "overheating" else 0.0))
        vibration = 0.025 + 0.00015 * abs(self.latest_speed) + (0.28 * ramp if self.scenario == "vibration_abnormality" else 0.0)
        measured_speed: float | None = self.latest_speed + float(self.rng.normal(0, 0.12))
        quality = dict.fromkeys(("speed", "current", "voltage", "temperature", "vibration", "load", "command"), 1.0)
        if self.scenario == "speed_sensor_drift" and active:
            measured_speed += 18.0 * ramp
        if self.scenario == "sensor_dropout" and active:
            measured_speed, quality["speed"] = None, 0.0
        sample = MotorSample(t, measured_speed, current, voltage, self.temperature_c, vibration, load + extra, requested, quality=quality, source="gazebo_joint_plus_python_electrical_thermal_vibration")
        result = self.edge.process(sample)
        result["gazebo_joint_position_rad"] = self.latest_position
        self.telemetry.publish(String(data=json.dumps(result, allow_nan=False)))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MachinePulseDriveNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
