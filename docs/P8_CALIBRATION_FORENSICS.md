# P8 calibration forensic report

## Scope and controls

This investigation used the immutable P7 `EventPredictiveMemory` and the original synthetic seeds **1, 7, and 42**, length 256. P7 weights, event gating, variance updates, and health behavior were not modified. Thresholds were empirical 95th percentiles of normal source-calibration sequences only. Fault/deviation labels were used only for evaluation.

Artifacts:

- `reports/p8/calibration_forensics.json`: complete per-seed traces and summaries.
- `reports/p8/forensics-console.txt`: execution record.
- `src/machinepulse/industrial/p8_forensics.py`: controlled diagnostics.
- The abnormal-learning stress probe deliberately forced updates and is excluded from valid benchmark metrics.

## Forensic findings

### 1. P7's detection failure is reproduced, not a reporting artifact

The P7 EWMA control reproduces the official trend:

| Seed | Novel false alarms | Missed deviations |
|---|---:|---:|
| 1 | 0.1294 | 0.6893 |
| 7 | 0.0054 | 0.9469 |
| 42 | 0.2102 | 0.5575 |

The large seed dependence is itself a reliability problem. A single threshold or favorable seed cannot represent performance.

### 2. Residual scale changes across conditions and time

Residual distributions are heteroscedastic and operating-context dependent. Source-calibration variance is not representative of novel-condition variance. Residuals are strongly temporally correlated, with lag-1 correlations commonly around **0.45–0.93**. This violates the intuitive independent-sample interpretation of a static per-step 95% interval and affects both alarm thresholds and sequential evidence.

Global RMS, robust MAD, entity-conditioned scales, and dropout-health scaling mostly exchange false alarms for missed deviations. Entity-conditioned scales use an explicit global fallback for unseen `entity-c`; they do not silently borrow an unknown entity's statistics.

### 3. Dropout is not the dominant explanation

For seed 1:

- full-health RMSE: **0.04904**;
- partial-health RMSE: **0.05115**.

The small difference does not explain the much larger calibration/detection failure. Health masking and dropout uncertainty remain necessary contracts, but simply increasing uncertainty during missing samples does not repair the residual-to-health mapping.

### 4. Late drift matters

For seed 1 unseen-condition rows:

- early-drift RMSE: **0.02463**;
- late-drift RMSE: approximately **0.04929**.

The error grows over the episode even without a labeled process fault. Normal concept drift and adaptation therefore confound static anomaly evidence.

### 5. Abnormal adaptation destroys surprise

The deliberate forced-abnormal-learning probe shows adaptation to the deviation and loss of surprise:

| Seed | Frozen surprise | Contaminated surprise | Contaminated updates |
|---|---:|---:|---:|
| 1 | 2.6294 | 0.7790 | 183 |
| 7 | 2.2346 | 0.8188 | 193 |
| 42 | 2.0443 | 0.8147 | 177 |

This is a direct demonstration that low prediction error after adaptation is not evidence of healthy equipment. Valid P8 evaluation never authorizes fault-sequence updates. Normal-learning declarations, alarm-based authorization, and quantile-update authorization are separate fields in the new monitor.

### 6. Longer horizons do not solve detection

Mean novel-condition RMSE at H1/H4/H8 was **0.08103 / 0.11128 / 0.15073**. At deviation onset it was lower: **0.05057 / 0.07316 / 0.09724**. A process deviation can be predictable after adaptation or have small one-step innovation while still representing an abnormal physical state. Multi-step prediction accuracy and equipment health are different quantities.

### 7. Persistence improves the auxiliary detector, not P7's physical rollout

Development-only blending showed:

| Auxiliary predictor | Novel RMSE | Unseen RMSE | Retention RMSE |
|---|---:|---:|---:|
| Persistence only | 0.025294 | 0.037157 | 0.041552 |
| 25% P7 + 75% persistence | 0.026439 | 0.035013 | 0.033528 |
| 50% P7 + 50% persistence | 0.035224 | 0.038333 | 0.029134 |
| P7 only | 0.061546 | 0.055940 | 0.035510 |

These are auxiliary one-step detection-predictor measurements. They are not claimed as improvements to P7's physical open-loop rollout. The P8 implementation therefore keeps `physical_predicted` and `auxiliary_predicted` separate.

### 8. Detection trade-offs remain

For the 25%-P7 auxiliary blend:

| Evidence | False alarms | Missed deviations | Coverage error |
|---|---:|---:|---:|
| Static global RMS | 0.0377 | 0.6969 | 0.02164 |
| Unsigned multi-timescale | 0.0781 | 0.4753 | not improved by sequential score |
| Unsigned CUSUM-like | 0.0817 | 0.4980 | not improved by sequential score |

A 50%-P7 multi-timescale blend reached approximately **0.1931** false alarms and **0.3425** missed deviations in the forensic sweep. It improves sensitivity but fails the false-alarm target. No tested forensic candidate met all primary criteria.

## Causal diagnosis

The evidence does not support a single defective MAD/EWMA formula or threshold. The dominant failure is the interaction of:

1. predictor/distribution shift across contexts and time;
2. temporally correlated, heteroscedastic residuals;
3. a residual-to-health mapping that treats predictable deviations and unpredictable normal operation inconsistently;
4. adaptation that can erase surprise if authorization is wrong.

The event gate affects updates and can amplify the third issue, but removing it is not a calibration solution. Health masking prevents invalid observations from entering state, but does not make residual variance transferable. Robust scale and sequential detectors are established tools, not a cure for an invalid residual model.

## Design consequences

P8 therefore tests competing monitors around an unchanged physical predictor, with:

- separate physical prediction, auxiliary prediction, uncertainty, evidence, learning authorization, abstention, and diagnostics;
- normal-only calibration and fault-sequence learning barriers;
- global and entity-conditioned scales with explicit fallback;
- instantaneous, multi-timescale, CUSUM-like, and conformal candidates;
- exact checkpoint and resource accounting;
- frozen final seeds and no post-result threshold relaxation.

The defensible development hypothesis is **redesign the residual/context model**, not declare calibration solved. Final held-out evidence is reported separately in `P8_FINAL_REPORT.md`.
