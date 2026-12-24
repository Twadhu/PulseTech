# P8 interview-ready demonstration

## Reproducible demo

```powershell
python -m machinepulse.cli p8-demo --equipment-id pump-p8-demo --equipment-type pump
```

This creates a SQLite store and JSON/Markdown diagnostic reports from a
deterministic simulated pump signal.

## Explain honestly

- equipment registry and contracts are implemented;
- CSV and deterministic acquisition work;
- sensor-health and layered diagnostics work;
- SQLite persistence works;
- serial/Modbus/MQTT are adapter contracts, not validated field drivers;
- NeuroCore remains shadow-only;
- no real field data or hardware energy claim is made.
