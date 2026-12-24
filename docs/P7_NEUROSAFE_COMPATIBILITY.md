# P7 NeuroSafe compatibility report

## Existing authority

NeuroSafe remains authoritative for CSP/LDA classification, SafetyGate decisions,
subject/session isolation, recorded EEG replay, and Gazebo control policy.
P7 validation code does not change or rerun these systems.

## Reusable P6 primitives

- entity/context state separation;
- fast/medium/slow state;
- sensor-health masks;
- surprise and persistent deviation;
- exact checkpoint format;
- explicit shadow-only evidence.

## Non-transferable content

- MachinePulse equipment transition matrices;
- fault labels;
- maintenance policies;
- load/speed action encodings;
- physical sensory calibration.

## Boundary test

P7 synthetic and benchmark records contain no actuator command field. Future
NeuroSafe integration must accept P6 evidence as shadow telemetry and never
change a SafetyGate decision or actuator output.
