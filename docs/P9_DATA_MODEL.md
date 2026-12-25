# P9 industrial data model

## Entities

- EquipmentProfile: identity, type, manufacturer, model, sensors, lifecycle.
- SensorObservation: timestamp, sensor, value, unit, quality, provenance.
- OperatingContextTransition: previous/current context, reason and confidence.
- DiagnosticExplanation: state, evidence, uncertainty, model, timestamp.
- ExperimentConfig/Record: dataset, equipment, seed, split, model, metrics.
- MaintenanceRecord: verified/unverified feedback and provenance.

SQLite is the initial knowledge store. Raw datasets remain outside Git.
