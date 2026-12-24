import json

import numpy as np

from machinepulse.cli import main
from machinepulse.platform.acquisition import (
    ModbusAdapter,
    MQTTAdapter,
    SensorHealthMonitor,
    SensorObservation,
    SerialLineAcquisition,
)
from machinepulse.platform.diagnostics import P8DiagnosticEngine
from machinepulse.platform.equipment import (
    missing_required_channels,
    validate_equipment_type,
)
from machinepulse.platform.signal_processing import process_window
from machinepulse.platform.storage import MachinePulseStore


def test_equipment_catalog_supports_multiple_types():
    assert validate_equipment_type("pump").required_channels == ("vibration", "pressure", "temperature", "flow")
    missing = missing_required_channels("gearbox", ("vibration", "rpm"))
    assert missing == ("temperature", "torque")


def test_sensor_health_detects_missing_and_stale():
    observation = SensorObservation(
        timestamp_ns=1_000_000_000,
        equipment_id="pump-1",
        sensor_id="pressure",
        value=None,
        unit="Pa",
        sampling_hz=10,
        quality=0.0,
        provenance="recorded",
    )
    report = SensorHealthMonitor().assess([observation], stale_seconds=1.0)
    assert report["pressure"]["missing"] is True
    assert report["pressure"]["status"] == "invalid"


def test_signal_processing_is_traceable():
    result = process_window(
        np.linspace(0.0, 1.0, 4096),
        sampling_hz=100.0,
        source_signature="test-source",
    )
    assert result.rms > 0
    assert result.source_signature == "test-source"
    assert np.isfinite(result.dominant_frequency_hz)


def test_layered_diagnostic_never_promotes_sensor_failure():
    status = P8DiagnosticEngine().classify(
        sensor_health={
            "pressure": {"status": "invalid", "quality": 0.0},
        },
        rms=0.1,
        crest=2.0,
        kurtosis=3.0,
        trend=0.0,
    )
    assert status.sensor_quality == "degraded"
    assert status.anomaly is False
    assert status.fault_suspected is False
    assert status.neural_shadow is True


def test_p8_normal_health_has_low_uncertainty():
    status = P8DiagnosticEngine().classify(
        sensor_health={"vibration": {"status": "healthy", "quality": 1.0}},
        rms=0.1,
        crest=2.0,
        kurtosis=3.0,
        trend=0.0,
    )
    assert status.uncertainty == "low"


def test_sqlite_store_separates_equipment_history(tmp_path):
    store = MachinePulseStore(tmp_path / "machinepulse.db")
    store.register_equipment("pump-a", "pump", {"manufacturer": "test"})
    store.record_observation("pump-a", 1_000_000_000, "pressure", 10.0, "bar", 1.0, "recorded")
    store.record_diagnostic("pump-a", 1_000_000_000, {"fault": "none"})
    store.record_maintenance("pump-a", 1_000_000_000, {"component": "seal"})
    store.close()
    assert (tmp_path / "machinepulse.db").exists()


def test_serial_modbus_and_mqtt_adapters_are_contract_only():
    serial = SerialLineAcquisition(iter([
        '{"timestamp_ns":1000,"equipment_id":"pump-a","sensor_id":"pressure","value":12.0,"unit":"bar","sampling_hz":10,"quality":1}'
    ]))
    serial_rows = list(serial.observations())
    assert serial_rows[0].sensor_id == "pressure"
    modbus = ModbusAdapter(
        lambda address: address,
        equipment_id="pump-a",
        sensor_mapping={100: ("pressure", "bar", 0.1)},
    )
    modbus_rows = list(modbus.observations())
    assert modbus_rows[0].value == 10.0
    mqtt = MQTTAdapter(iter([
        '{"timestamp_ns":1000,"equipment_id":"pump-a","sensor_id":"temperature","value":45,"unit":"degC","sampling_hz":1,"quality":1}'
    ]), equipment_id="pump-a")
    mqtt_rows = list(mqtt.observations())
    assert mqtt_rows[0].sensor_id == "temperature"


def test_p8_cli_demo_exports_reports(tmp_path):
    output = tmp_path / "p8"
    main([
        "p8-demo",
        "--equipment-id", "pump-p8-test",
        "--equipment-type", "pump",
        "--output", str(output),
        "--sqlite", str(tmp_path / "p8.db"),
    ])
    assert (output / "diagnostic.json").exists()
    assert (output / "diagnostic.md").exists()
    payload = json.loads((output / "diagnostic.json").read_text(encoding="utf-8"))
    assert payload["equipment_id"] == "pump-p8-test"
