# P8 prior art and design decisions

## Research method

Eleven focused search/review rounds covered robust scale, EWMA variance, machinery context, sequential change detection, conformal inference, selective prediction, out-of-distribution detection, multi-timescale evidence, contamination-resistant learning, embedded fixed-point arithmetic, and neuromorphic deployment frameworks. Preference was given to primary papers, official documentation, and established implementations. No global algorithmic novelty is claimed.

## Established methods and implications

| Area | Source | P8 implication |
|---|---|---|
| Robust scale | Rousseeuw and Croux, *Alternatives to the Median Absolute Deviation*; MAD interval analysis at https://arxiv.org/html/1910.00229v5 and https://wis.kuleuven.be/stat/robust/papers/publications-1993/rousseeuwcroux-alternativestomedianad-jasa-1993.pdf | MAD is a useful robust scale candidate, not a distribution-free anomaly guarantee. Missing channels must be excluded rather than treated as zero residuals. |
| EWMA variance | RiskMetrics technical document and Stanford EWMM: https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a and https://web.stanford.edu/~boyd/papers/pdf/ewmm.pdf | EWMA is cheap and hardware-friendly but can adapt away a deviation. P7's EWMA remains a control. |
| Context-aware machinery detection | https://lirias.kuleuven.be/retrieve/e1bd60ca-4ed2-4343-a6be-ed454ffa2957 | Operating context matters. P8 compares entity conditioning with an explicit global fallback rather than assuming every unseen context has calibrated statistics. |
| CUSUM/sequential evidence | Window-limited CUSUM: https://arxiv.org/pdf/2206.06777 | Sequential accumulation can improve sensitivity to persistent changes but also accumulates normal drift and correlated residuals. It is evaluated, not presumed superior. |
| Adaptive conformal inference | Gibbs and Candès, https://arxiv.org/abs/2106.00170 | Online quantile adaptation is possible only on authorized declared-normal samples. Temporal dependence/distribution shift prevents a blanket distribution-free claim. |
| Selective prediction | https://proceedings.neurips.cc/paper_files/paper/7073-selective-classification-for-deep-neural-networks.pdf | Warm-up and all-missing observations abstain. Low prediction error alone does not justify a healthy diagnostic. |
| Out-of-distribution detection | KNN OOD: https://proceedings.mlr.press/v162/sun22d.html | KNN/deep OOD ensembles were rejected for the current reference: memory, compute, and cached-data coverage were not justified by a demonstrated need. |
| Fixed-point arithmetic | Arm CMSIS-DSP fixed-point types: https://arm-software.github.io/CMSIS-DSP/main/group__FIXED.html | CMSIS offers established Q15/Q31/float32 primitives, but saturation, accumulation, and rounding are operation-specific. P8 tests its own Q16.16 implementation instead of assuming speed or safety. |
| Neuromorphic deployment | Lava documentation at https://lava-nc.org/; Nengo embedded neurorobotics at https://arxiv.org/abs/2007.10227; Brian2Lava at https://brian2lava.gitlab.io/files/Brian2Lava_2023-11-28.pdf | Event-based processes and backend mappings are research options. They do not establish that spiking conversion improves this predictor's accuracy, calibration, latency, or energy. |

## Candidate decisions

### Retained controls

- Immutable P7 physical predictor and P7 EWMA detection.
- Persistence prediction and persistence-derived residuals.
- Real-data direct transfer and normal-only target adaptation.
- Original three-seed matrix and exact chronological rollout behavior.

### Implemented candidates

1. **Global RMS**: minimum-complexity per-channel scale and instantaneous RMS evidence.
2. **Global robust**: healthy-observation MAD scale with a numerical floor.
3. **Entity robust**: entity-conditioned scale with global fallback for unseen entities.
4. **Unsigned sequential**: two-timescale positive residual evidence.
5. **Signed CUSUM-like**: leaky positive/negative per-channel accumulation.
6. **Conservative auxiliary**: 25% P7 + 75% persistence, static global RMS.
7. **Sensitive auxiliary**: the same auxiliary predictor with signed two-timescale evidence.
8. **Normal-only conformal**: empirical standardized-residual quantiles, with optional quantile adaptation only on authorized normal samples.
9. **Intermediate trade-off**: 50% P7 auxiliary with unsigned multi-timescale evidence, retained to expose the sensitivity/false-alarm trade-off.

All use the same observations, delayed actions, health, chronological state, and authorized normal-learning regions. Hyperparameters were frozen before the final held-out seeds.

### Rejected complexity

A lightweight ensemble or KNN OOD detector was not added. The forensic evidence identifies residual distribution shift and authorization defects, not a demonstrated need for a larger model. The preferred resource contract is at most 16 KiB of live array payload and 90 prediction MACs; added complexity must be justified by evidence rather than novelty.

## Separation of responsibilities

The new `ReliableDeviationMonitor` does not subclass or modify `EventPredictiveMemory`.

- **Physical prediction**: P7 shared readout, residual adapters, multi-timescale state, and delayed actions.
- **Auxiliary prediction**: explicit convex P7/persistence blend for detection only.
- **Uncertainty**: normal-calibrated per-channel scale and empirical interval quantile, with dropout growth.
- **Evidence**: selected instantaneous or sequential statistic.
- **Learning authorization**: external normal-learning request plus warm-up/health/alarm checks; evaluation fault labels act only as a defensive learning barrier.
- **Diagnostics**: evidence, threshold, alarm, abstention, fallback, update, and quantile-update fields.
- **Checkpoints**: deterministic JSON-compatible scale, quantile, threshold, and session state.

The physical rollout metric uses only `physical_predicted`. Auxiliary interval coverage and RMSE are explicitly labeled and never substituted for physical rollout accuracy.

## Embedded numerical decisions

The portable reference fixes the core configuration at two observation channels, two actions, three action taps, and 15 features. It implements:

- scalar float64 operation order matching C99;
- explicit float32 state;
- signed Q16.16 storage, signed 64-bit MACs, ties-away rounding, and saturation;
- adapter-only leakage and norm clamping, exactly as in P7;
- event-gated, health-masked NLMS and monitor-authorized adaptation;
- host-compiled probes with counters for saturation and 64-bit overflow.

A random-model adaptive stress exposed Q16 event-gate divergence after 1,705 steps and maximum prediction error around 0.0667. The trained conservative candidate passed its separate 2,000-step envelope with maximum error 0.000137884 and no decision mismatches. These are different declared probes; neither is hidden or generalized to all models.

## Neuromorphic pathway decision

No spiking conversion was integrated into the validated predictor. The existing P7 compact LIF reservoir is substantially worse on prediction and uses more operations/state. A future isolated proof of concept is justified only for event-driven scheduling or local state/plasticity research with explicit accuracy and resource controls. Nengo, Brian2, snnTorch, and Lava remain optional research tools; installing every framework would not answer the scientific question.

## References and reproducibility

Machine-readable forensic, development, real-data, and numerical artifacts are under `reports/p8/`. Reproduction commands are consolidated in `P8_FINAL_REPORT.md`. Software results do not establish physical-device energy, timing, medical safety, or physical safety.
