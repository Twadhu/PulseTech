# P-Innovation 2027 interview demonstration

## Demonstration 1: simulation data flow

```powershell
python -m machinepulse.cli platform-demo --equipment-id motor-demo-001 --seed 7
```

This registers an electric motor, runs the existing Python motor simulator,
processes real edge telemetry, stores one diagnostic record, and returns a
maintenance recommendation. NeuroCore is shadow-only.

## Demonstration 2: recorded CSV

Create a CSV with `timestamp_s`, `speed`, `current`, `voltage`,
`temperature`, `vibration`, `load`, and `command`, then run:

```powershell
python -m machinepulse.cli platform-demo --equipment-id motor-recorded-001 --csv recorded.csv
```

## Demonstration 3: Studio

```powershell
python -m machinepulse_studio
```

Studio already consumes actual backend telemetry and exposes simulation
controls, safety release confirmation, diagnostics, experiments, and JSON/CSV
export.

## Honest claims

The current foundation demonstrates simulation and recorded CSV ingestion,
equipment identity isolation, diagnostic evidence, maintenance feedback,
safe compensation recommendations, and NeuroCore shadow telemetry. CWRU,
Paderborn, and NASA experiments are laboratory research, not field deployment.
