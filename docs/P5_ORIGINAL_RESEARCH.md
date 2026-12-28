# P5 original neural physical-intelligence research

## Main hypothesis

Physical intelligence should represent **expected sensory dynamics**, not only
fault classes. A compact predictive multi-timescale memory learns normal
transitions within a machine context, emits surprise on mismatch, and updates
only low-surprise transitions. It separates short-term residual, slow context
memory, and consolidated normal dynamics.

Falsifiable prediction: predictive surprise will identify held-out fault
windows and retain normal windows across RPM/operating-condition changes better
than a static fault classifier trained on labels.

## Alternative hypotheses

1. **Event-triggered local plasticity:** update only when surprise crosses a
   normal-only gate, minimizing updates and memory writes.
2. **Sparse temporal reservoir:** fixed sensory recurrence produces reusable
   dynamics features before a small task readout.

## Unsolved limitations from P0-P4

- cross-machine classification was strong only within matched distributions;
- held severity and cross-dataset transfer failed;
- Paderborn leave-bearing-out varied dramatically by damage identity;
- NASA IMS did not support a validated early-warning threshold;
- SNN advantage remained seed/split-dependent;
- adaptation and replay need forgetting and machine-retention metrics.

## Status rules

- **PROVEN:** only results with leakage-safe test partitions and reproducible
  reports.
- **PROMISING:** result exceeds a conventional control on one or more held
  split but requires seed/cross-machine expansion.
- **EXPERIMENTAL:** mechanism implemented but result not yet reproduced.
- **FAILED:** falsified on a declared gate or negative evidence.

## Proposed interfaces

```text
PhysicalSensoryFrame
  entity_id, sensor_id, timestamps, channels

PredictiveState
  short_error, long_error, expected_vector, surprise

EventTrigger
  update_allowed, confidence, reason

TaskEvidence
  label, uncertainty, source_model, memory_checkpoint
```
