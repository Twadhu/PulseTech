# P9 reproducible demonstration

```powershell
python -m machinepulse.cli p9-demo --equipment-id motor-p9-demo --scenario sudden_fault --seed 17 --steps 300
```

The command creates:

- SQLite experiment record;
- JSON result;
- Markdown report;
- deterministic simulated frames;
- moving-average/persistence baseline metrics.

The scenario is software simulation. It is not physical-machine evidence or RUL.
