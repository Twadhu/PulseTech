# P8 real-data transfer and adaptation report

## Data, splits, and claims

Experiments used the preserved cached CWRU and Paderborn recordings without changing the source data. Feature normalization was fitted on source training windows only. Source and target recording lists are disjoint. Within target normal recordings, the first half is used for context calibration or normal-only adaptation; the second half and every fault recording are evaluation-only. Hyperparameters were fixed before evaluation, and fault labels/sequences never enabled training, calibration, or adaptation.

![Real-data transfer results](../reports/p8/figures/p8_real_transfer.png)

Two limitations constrain every interpretation:

- **CWRU:** 2 source normal recordings and 28 target recordings (2 normal, 26 fault). Bearing identity is unavailable in the cached metadata, so independent-bearing validation is `null`, not passed or claimed.
- **Paderborn:** 60 source normal and 80 target recordings (20 normal K001, 60 fault KA01/KI01/KI05). Source and target recording IDs do not overlap, but normal bearing **K001 occurs in both source and target**. This is operating-condition transfer, not independent-bearing validation.
- Both datasets are passive recordings. Action history is not a controlled intervention, and no causal action-effect prediction claim is made.

Normal interval coverage and fault interval coverage are reported separately. Auxiliary intervals belong to the detection predictor, not the P7 physical rollout predictor.

## CWRU results

### Controls and source-normalization audit

P7 direct shared transfer retained its high fault separation but poor normal prediction. Normal-only adaptation substantially lowered normal RMSE while making fault separation worse. Persistence had much better normal RMSE than direct P7 but poor detection.

| Method | Balanced accuracy | Normal RMSE | False alarm | Missed fault | Normal 95% auxiliary coverage | Fault 95% auxiliary coverage |
|---|---:|---:|---:|---:|---:|---:|
| P7 direct shared transfer | 0.923182 | 5.694680 | 0.000000 | 0.153635 | not applicable | not applicable |
| P7 normal-only adaptation | 0.884774 | 1.232762 | 0.000000 | 0.230453 | not applicable | not applicable |
| Persistence | 0.650390 | 1.102564 | 0.064103 | 0.635117 | not applicable | not applicable |
| Context calibration only | **0.991525** | 5.120562 | **0.016949** | **0.000000** | 0.992938 | 0.069273 |
| Conservative auxiliary | 0.987288 | 5.120562 physical | 0.025424 | 0.000000 | 0.984463 | 0.090306 |
| Sensitive auxiliary | 0.988096 | 5.120562 physical | **0.016949** | 0.006859 | 0.975989 | 0.112940 |
| Conformal auxiliary | 0.987288 | 5.120562 physical | 0.025424 | 0.000000 | 0.980226 | 0.079561 |
| Fair normal weight adaptation | 0.973571 | 1.232762 | 0.025424 | 0.027435 | 0.978814 | 0.131230 |
| Selective weight adaptation | 0.975628 | **1.120824** | 0.025424 | 0.023320 | 0.978814 | 0.117741 |

“Physical” normal RMSE is deliberately distinguished from auxiliary RMSE. For context-only calibration, the reported auxiliary RMSE equals the physical path; for the blended monitors, CWRU auxiliary RMSE was 70.112760 despite good detection. This is another reason not to equate anomaly-separation performance with accurate physical prediction.

Source-normalized features have RMS 1 by construction. First-half target normal features have normalized RMS values from 0.770429 to 1.275004 and mean shifts from −1.024151 to +0.566986 source standard deviations. The mismatch is channel- and context-dependent rather than a single global scale error. Source normalization therefore contributes to transfer mismatch, but the experiment does not identify it as the sole cause.

### Interpretation

1. **Why can CWRU normal prediction be poor while balanced accuracy is high?** The normal/fault decision is based on standardized deviation evidence, not absolute RMSE. Context calibration absorbs large but systematic normal residuals, while fault residuals remain much more extreme. Good separation does not imply a good physical model.
2. **Why does normal-only adaptation hurt separation?** Weight adaptation reduces normal prediction error and changes the residual distribution/decision boundary. Faults are not used in learning, but the resulting model no longer has the same normal-versus-fault contrast. Direct P7 missed 0.153635; normal adaptation missed 0.230453.
3. **Is context calibration more useful than weight adaptation here?** Yes for fault separation: context-only balanced accuracy was 0.991525 versus 0.975628 for selective adaptation and 0.973571 for fair normal weight adaptation. Weight adaptation was better only for normal physical RMSE.
4. **Does selective adaptation solve transfer?** No. It modestly improved balanced accuracy and normal RMSE relative to unselective normal adaptation, but remained below context-only detection and did not establish independent-bearing generalization.

## Paderborn results

| Method | Balanced accuracy | Normal RMSE | False alarm | Missed fault | Normal 95% auxiliary coverage | Fault 95% auxiliary coverage |
|---|---:|---:|---:|---:|---:|---:|
| P7 direct shared transfer | **0.986067** | 0.783511 | **0.025410** | **0.002456** | not applicable | not applicable |
| P7 normal-only adaptation | 0.983065 | 0.822019 | 0.033871 | 0.000000 | not applicable | not applicable |
| Persistence | 0.543220 | 1.215461 | 0.039344 | 0.874216 | not applicable | not applicable |
| Context calibration only | 0.977134 | **0.767758** | 0.043548 | 0.002183 | 0.966667 | 0.473579 |
| Conservative auxiliary | 0.595909 | 0.767758 physical | 0.054839 | 0.753342 | 0.951613 | 0.853161 |
| Sensitive auxiliary | 0.962634 | 0.767758 physical | 0.056452 | 0.018281 | 0.961022 | 0.866348 |
| Conformal auxiliary | 0.595909 | 0.767758 physical | 0.054839 | 0.753342 | 0.942204 | 0.842701 |
| Fair normal weight adaptation | 0.626072 | 0.822019 | 0.056452 | 0.691405 | 0.954301 | 0.826648 |
| Selective weight adaptation | 0.621706 | 0.787251 | 0.056452 | 0.700136 | 0.952957 | 0.831560 |

Paderborn blended-monitor auxiliary RMSE was 1.335984 without weight adaptation, 1.440478 with fair adaptation, and 1.420700 with selective adaptation. These values are not physical-rollout scores.

First-half target normalized RMS ranged from 0.837821 to 1.170922; mean shifts ranged from −0.923108 to +0.497737 source standard deviations. The mismatch is smaller than CWRU's largest shift but remains context-dependent.

### Interpretation

- Direct P7 remained the strongest balanced-accuracy control. Context-only calibration was close but not an improvement (0.977134 versus 0.986067).
- The conservative persistence-heavy monitor failed catastrophically on fault sensitivity: missed 0.753342. Conformal intervals changed coverage slightly but did not fix evidence/alarm behavior.
- Sensitive sequential evidence recovered much of that loss (missed 0.018281) but exceeded a 5% false-alarm operating point (0.056452).
- Normal and selective adaptation were harmful under the conservative monitor, with missed rates around 0.69–0.70. Adaptation is not universally beneficial even when restricted to declared-normal observations.

## Cross-dataset conclusion

No single P8 monitor dominated across synthetic, CWRU, and Paderborn evidence. Context calibration is the most defensible real-data direction because it improves CWRU separation without the instability of weight adaptation, but it did not improve Paderborn over direct P7 and did not repair CWRU normal physical prediction. Dataset-specific operating points must not be presented as a universally calibrated detector.

The next research iteration should prioritize recording- and bearing-disjoint target-normal calibration, explicit context-shift models, and evaluation of physical prediction and deviation evidence as separate objectives. Any independent-bearing claim requires recordings with verified bearing identities and disjoint splits that the current CWRU cache cannot provide and the current Paderborn normal split does not supply.

Machine-readable values, identities, normalization audits, and split contracts are preserved in `../reports/p8/real.json`.
