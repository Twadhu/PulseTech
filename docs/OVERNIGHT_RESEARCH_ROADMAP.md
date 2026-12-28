# Overnight industrial research roadmap

## PROVEN

- CWRU load-forward and recording-disjoint fused baselines.
- Paderborn held-condition normal versus real inner-race damage for K001/KI01.
- CWRU 32-hidden SNN population and dynamic-int8 ANN memory/accuracy.
- CWRU shadow adaptation no-regression over 20% target RPM adaptation.

## PROMISING

- Envelope-only sensory representation.
- Sparse and smaller SNN populations.
- Reversed-load CWRU generalization.
- Cross-dataset binary normal/fault transfer.
- CUSUM as a chronological baseline.

## EXPERIMENTAL

- Paderborn leave-one-bearing-out across additional identities.
- Calibrated confidence and bootstrap intervals.
- CWRU noise/sensor-gain robustness.
- CWRU and Paderborn domain adaptation.
- Replay-based continual learning.
- Multi-sensor and current/acoustic fusion.

## FAILED

- CWRU 21-mil unseen fault-size split.
- NASA IMS 95-percentile isolation threshold and CUSUM early warning.
- Paderborn held-normal binary fold with no normal class in training.
- P4 32-window neural claims as the primary industrial result.

## Next stage

1. Complete additional Paderborn identities and leave-one-bearing-out.
2. Add confidence calibration to the SNN and ECE comparison.
3. Build replay-based catastrophic-forgetting experiments.
4. Use the first identifiable Paderborn identity split as cross-bearer validation.
5. Use NASA first/third test runs only with documented failure chronology.
6. Expand CWRU with random noise, gain, RPM, and fault-size stress.
7. Prepare GPU Colab jobs for multi-seed SNN and sparse recurrent runs.
8. Keep NeuroCore core implementation separate until a mechanism clears
   cross-dataset and confidence gates.
