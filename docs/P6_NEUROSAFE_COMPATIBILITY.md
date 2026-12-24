# P6 NeuroSafe compatibility

## Reusable primitives

NeuroSafe can eventually reuse:

- entity/context-isolated state;
- fast/medium/slow state smoothing;
- sensor-health masks;
- surprise and persistence evidence;
- SHA-256 checkpoint format;
- explicit rollback;
- shadow-only evidence contracts.

## Non-transferable content

Do not transfer:

- MachinePulse transition matrices;
- MachinePulse equipment identities;
- fault labels;
- maintenance recommendations;
- load/speed action encodings.

## Authority boundary

NeuroSafe's CSP/LDA baseline and SafetyGate remain authoritative. P6 evidence
may become an additional shadow signal only after independent replay and
subject/session isolation tests.
