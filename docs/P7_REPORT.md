# P7 independent validation report

## P6 forensic audit

Ten findings are stored in `reports/p6_forensic_audit.json`. High-severity items
include missing sensor target learning, test threshold and recording separation,
and the P6 missed-fault gates. Medium findings include checkpoint configuration
restoration and normalized surprise reporting.

## Benchmark infrastructure

P7 provides split-overlap validation, SHA-256 record hashing, deterministic
seeds, repeated runs, synthetic replay, baselines, metrics, and resource estimates.
An intentional overlap test rejects a test recording that is also in training.

## Synthetic baselines

Seed 17 deterministic three-machine replay produced:

- persistence: MAE 0.2584, RMSE 0.3309;
- moving average: MAE 0.2600, RMSE 0.3092;
- linear state space: MAE 0.2545, RMSE 0.2956;
- online adaptive linear: MAE 0.2578, RMSE 0.3196.

These are software simulation baselines, not field predictions.

## P6 negative evidence

CWRU P6 missed 96.5635% faults and Paderborn P6 missed 95.3301% faults.
P6 is not promoted from those experiments.

## Test results

P7 validation suite: 53 passed, 1 skipped. Ruff clean.

## Hardware model

Hardware estimates are not measured energy or physical readiness.
Checkpoint size and CPU timing remain independent resource evidence.
