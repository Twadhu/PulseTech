# P8 MachinePulse industrial platform architecture

## Boundaries

- Equipment registry defines identity and required sensors.
- Acquisition emits timestamped, sourced sensor observations.
- SensorHealthMonitor separates missing/stale/quality from fault diagnosis.
- Signal processing creates traceable derived features.
- P8DiagnosticEngine separates anomaly, fault, degradation, confidence and shadow status.
- MachinePulseStore uses SQLite and separates observations, diagnostics, maintenance and models.
- Existing Edge and NeuroCore adapter remain shadow-only and authority-neutral.

## Data flow

```mermaid
flowchart LR
    A[CSV, simulation, serial, Modbus, MQTT] --> B[Acquisition adapters]
    B --> C[Sensor health]
    C --> D[Signal processing]
    D --> E[Normal/anomaly/fault/degradation layers]
    E --> F[Authoritative existing diagnostics]
    E --> G[NeuroCore shadow evidence]
    F --> H[Maintenance feedback]
    G --> H
    H --> I[Studio and reports]
    F --> J[SQLite knowledge store]
    G --> J
    H --> J
```
