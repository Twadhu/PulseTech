# P6 unified MachinePulse-NeuroCore architecture

## Ownership

MachinePulse owns equipment identity, sensor interpretation, diagnostic
taxonomy, maintenance policy, and UI/reporting. NeuroCore owns reusable
prediction state, learning, checkpoint state, and event mechanisms.

## Boundary

`P6EquipmentMemory` wraps `ActionPhysicalPredictionCircuit`. It is shadow-only.
It emits `P6PhysicalEvidence` with predicted/observed vectors, surprise,
uncertainty and sensor-health. Existing MachinePulse diagnostics remain
authoritative.

## NeuroSafe compatibility

NeuroSafe can reuse generic transition-prediction and sensor-health primitives
without receiving MachinePulse equipment identities, learned transition
matrices, or fault labels. SafetyGate and subject/session isolation remain
unchanged.
