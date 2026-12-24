# P6 unified predictive physical-intelligence report

## Main result

P6 implemented action-conditioned normal-transition prediction with
fast/medium/slow state, sensor health, event updates, persistent deviation
and exact equipment/context checkpointing.

## Failed/negative dataset results

- CWRU held-RPM P6: 51.2944% balanced accuracy, 96.5635% missed faults,
  0.8475% normal false alarms.
- Paderborn held-condition P6: 49.9156% balanced accuracy, 95.3301% missed
  faults, 4.8387% normal false alarms.

These are negative results. P6 should not be promoted from them.

## What works

- deterministic entity/context isolation;
- sensor-health masking;
- atomic checksum checkpoint save/load;
- independent equipment memory paths;
- P6 evidence remains shadow-only;
- existing MachinePulse/NeuroSafe diagnostic authorities remain unchanged.

## Remaining evidence gaps

- real action-conditioned intervention data;
- held-bearing P6 replication;
- noise and dropout with source-only thresholds;
- fixed-point replay;
- hardware latency/power;
- NeuroSafe subject/session transfer.
