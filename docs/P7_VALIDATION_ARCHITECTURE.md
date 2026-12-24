# P7 independent validation architecture

## Boundaries

P7 validates algorithms independently of Kimi's P7 architecture and P6 implementation.
It provides split-safe benchmarks, synthetic replay, baselines, metrics, resource
models, and safety regressions.

## Components

- benchmark engine;
- manifest and SHA-256 input hashing;
- recording/entity/condition/action split validator;
- synthetic multi-machine physical environment;
- persistence, moving-average, linear state-space, online-linear baselines;
- P6/NeuroCore integration hook;
- prediction/classification metrics;
- calibration and resource estimates.

## Safety

P7 results are shadow-only. Existing MachinePulse diagnostics, NeuroSafe CSP/LDA,
and SafetyGate remain authoritative. No experiment authorizes actuation.
