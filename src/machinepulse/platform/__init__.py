"""MachinePulse product application foundation."""

from .acquisition import (
    CsvSensorAcquisition,
    ModbusAdapter,
    MQTTAdapter,
    SensorHealthMonitor,
    SensorObservation,
    SerialLineAcquisition,
)
from .contracts import (
    AcquisitionFrame,
    EquipmentProfile,
    SensorChannel,
)
from .diagnostics import DiagnosticStatus, P8DiagnosticEngine
from .equipment import (
    EQUIPMENT_CATALOG,
    EquipmentSpec,
    missing_required_channels,
    validate_equipment_type,
)
from .ingestion import CsvMotorAcquisition, DataIngestion
from .model_registry import ModelRegistration, ModelRegistry
from .pipeline import EquipmentDiagnosticPipeline, MaintenanceFeedback
from .registry import EquipmentRegistry
from .reporting import export_diagnostic_markdown, export_diagnostic_report
from .signal_processing import ProcessedFeatures, process_window
from .storage import MachinePulseStore

__all__ = [
    "EQUIPMENT_CATALOG",
    "AcquisitionFrame",
    "CsvMotorAcquisition",
    "CsvSensorAcquisition",
    "DataIngestion",
    "DiagnosticStatus",
    "EquipmentDiagnosticPipeline",
    "EquipmentProfile",
    "EquipmentRegistry",
    "EquipmentSpec",
    "MQTTAdapter",
    "MachinePulseStore",
    "MaintenanceFeedback",
    "ModbusAdapter",
    "ModelRegistration",
    "ModelRegistry",
    "P8DiagnosticEngine",
    "ProcessedFeatures",
    "SensorChannel",
    "SensorHealthMonitor",
    "SensorObservation",
    "SerialLineAcquisition",
    "export_diagnostic_markdown",
    "export_diagnostic_report",
    "missing_required_channels",
    "process_window",
    "validate_equipment_type",
]
