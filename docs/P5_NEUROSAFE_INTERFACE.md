# P5 generic sensory interface for NeuroSafe

## Scope

NeuroSafe can consume generic predictive sensory evidence. It must not consume
or modify fault-specific task decisions or SafetyGate authority.

## Transfer contract

```python
GenericSensoryEvidence(
    entity_id,
    context_id,
    timestamp_ns,
    surprise_score,
    uncertainty,
    expected_channel_vector,
    observed_channel_vector,
    event_triggered,
)
```

Task-specific output weights remain outside the shared circuit. A bearing
classifier or EEG decoder owns its own readout and policy. NeuroSafe receives
anomaly evidence and applies its authoritative safety policy.

## Integration

- MachinePulse supplies mechanical surprise.
- NeuroSafe supplies EEG or robotic context surprise.
- Shared NeuroCore circuit supplies bounded transition prediction and memory.
- No P5 output may approve physical actuation or bypass a SafetyGate.
