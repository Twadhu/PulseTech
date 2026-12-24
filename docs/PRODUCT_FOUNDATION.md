# MachinePulse product foundation

## Implemented

- Typed MotorSample and platform AcquisitionFrame contracts.
- Sensor channels with units, sampling frequency, calibration, and quality.
- Equipment registry persisted in JSON with per-equipment isolation.
- Diagnostic and maintenance history stored per equipment identity.
- CSV recorded-data ingestion for motor sensor fields.
- EquipmentDiagnosticPipeline that reuses existing MachinePulseEdge.
- NeuroCore remains shadow-only in this pipeline.
- Maintenance feedback is inspect/monitor/continue text; it does not actuate.

## Data provenance

Every acquisition frame carries `source` and `provenance`. Supported source
categories are:

- `python_simulation`;
- `recorded_csv`;
- future `live_sensor` adapters.

The system does not infer provenance from channel values. Recorded CWRU/Paderborn
and NASA research data remain outside Git.

## Architecture

```mermaid
flowchart LR
    S[SensorSource or recorded CSV] --> I[Data ingestion]
    I --> V[Validation and timestamping]
    V --> P[EquipmentDiagnosticPipeline]
    P --> D[Existing diagnostic engine]
    D --> R[Reference detectors]
    D --> N[NeuroCore shadow adapter]
    P --> F[Maintenance feedback]
    P --> T[Studio telemetry]
    F --> H[Human review]
    T --> ST[Studio foundation]
```

## Not implemented

- production field acquisition;
- real sensor drivers;
- cloud synchronization;
- physical actuation;
- field-proven RUL;
- universal equipment support.
