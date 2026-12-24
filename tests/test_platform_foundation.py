import csv
from itertools import islice

from machinepulse.platform import (
    CsvMotorAcquisition,
    DataIngestion,
    EquipmentDiagnosticPipeline,
    EquipmentProfile,
    EquipmentRegistry,
    SensorChannel,
)
from machinepulse.simulation import MotorSimulator


def test_equipment_registry_is_persistent_and_isolated(tmp_path):
    registry = EquipmentRegistry(tmp_path / "equipment.json")
    motor_a = EquipmentProfile(
        "motor-a", "electric_motor",
        sensors=(SensorChannel("vibration", "g", 100),),
    )
    motor_b = EquipmentProfile(
        "motor-b", "electric_motor",
        sensors=(SensorChannel("vibration", "g", 100),),
    )
    registry.register(motor_a)
    registry.register(motor_b)
    registry.record_diagnostic("motor-a", {"fault": "mechanical_resistance"})
    registry.record_maintenance("motor-b", {"action": "inspect"})

    reloaded = EquipmentRegistry(tmp_path / "equipment.json")
    assert reloaded.get("motor-a").diagnostic_history[-1]["fault"] == "mechanical_resistance"
    assert reloaded.get("motor-b").maintenance_records[-1]["action"] == "inspect"
    assert reloaded.get("motor-b").diagnostic_history == ()


def test_csv_ingestion_is_validated_and_converts_to_motor_sample(tmp_path):
    csv_path = tmp_path / "recorded.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("timestamp_s", "speed", "current", "voltage", "temperature", "vibration", "load", "command"))
        writer.writeheader()
        writer.writerow({"timestamp_s": "1.25", "speed": "60", "current": "13", "voltage": "18", "temperature": "26", "vibration": "0.05", "load": "0.2", "command": "60"})
    frames = list(CsvMotorAcquisition(csv_path).frames())
    assert len(frames) == 1
    sample = DataIngestion().motor_sample(frames[0])
    assert sample.timestamp_s == 1.25
    assert sample.source == "recorded_csv"
    assert sample.validation_errors() == ()


def test_csv_ingestion_accepts_utf8_bom(tmp_path):
    csv_path = tmp_path / "bom.csv"
    csv_path.write_text(
        "\ufefftimestamp_s,speed,current,voltage,temperature,vibration,load,command\n"
        "0.1,60,13,18,26,0.05,0.2,60\n",
        encoding="utf-8",
    )
    frames = list(CsvMotorAcquisition(csv_path).frames())
    assert len(frames) == 1
    assert DataIngestion().motor_sample(frames[0]).timestamp_s == 0.1


def test_platform_pipeline_preserves_shadow_neural_boundary():
    equipment = EquipmentProfile(
        "motor-shadow-001",
        "electric_motor",
        sensors=(SensorChannel("vibration", "g", 100),),
    )
    pipeline = EquipmentDiagnosticPipeline(equipment, seed=7)
    frame = next(islice(MotorSimulator("sensor_dropout", 7).frames(), 10, 11))
    telemetry, feedback = pipeline.process(frame.sample)
    assert feedback.equipment_id == "motor-shadow-001"
    assert feedback.neural_shadow is True
    assert telemetry["source"] == "python_simulation"
    assert "actuation" not in telemetry["approved_simulation_action"] if telemetry["approved_simulation_action"] else True
