"""Run: machinepulse simulate --scenario sensor_dropout --seed 1"""

from machinepulse import MachinePulseEdge
from machinepulse.simulation import MotorSimulator

edge = MachinePulseEdge(seed=1)
for frame in MotorSimulator("sensor_dropout", 1).frames():
    telemetry = edge.process(frame.sample)
print({"final_health": telemetry["machine_health"], "fault": telemetry["detected_fault"], "safety": telemetry["safety"], "virtual_speed": telemetry["virtual_speed"]})
