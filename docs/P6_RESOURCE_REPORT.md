# P6 resource and hardware report

## Measured resource inputs

- state: fast, medium, slow vectors;
- transition matrix: `(sensory_dimensions + action_dimensions) x sensory_dimensions`;
- per-entity persistent state and sensor-health vector;
- no physical hardware energy claim.

## Recommended MCU/FPGA subset

- fixed-point sensory and action vectors;
- dense linear transition first;
- sparse event-driven surprise threshold second;
- fixed-width checkpoint pages;
- independent entity/context memory slots;
- host-verified float32 replay baseline.

## Deployment gates

Do not report hardware readiness until fixed-point replay, timing, memory, and
power measurements are repeated on a physical bench.
