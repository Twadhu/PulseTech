# P8 pre-registered acceptance and evaluation contract

## Status and immutability

This contract is recorded before P8 candidate final evaluation. P7 commit `a3ba045e247b84d5ad7a7a122d71944b15804228` and NeuroCore commit `6b233e77c332c06ec8591142c26aac01e4351b3a` are immutable controls. Thresholds must not be silently relaxed after seeing final results. Any revision requires a dated rationale, must occur before final held-out evaluation, and must leave the original target visible.

## Primary research targets

The primary synthetic metrics are aggregates over final held-out seeds. A candidate is eligible for **advance** only if every primary target is satisfied without hidden test-label tuning or unauthorized adaptation.

| Metric | P7 reference | P8 advance target | Direction |
|---|---:|---:|---|
| Novel-condition false-alarm rate | 0.115000 | **< 0.05** | Lower |
| Missed-deviation rate | 0.731258 | **< 0.40** | Lower |
| Calibration coverage error | 0.255510 | **< 0.10** | Lower |
| H8 open-loop RMSE | 0.1115636466 | **≤ 0.11714182897** | No more than 5% worse |
| Update frequency | 0.3219601048 | **≤ 0.40** | Lower or equal |
| Unseen-condition RMSE | 0.0559456217 | **≤ 0.0615401838** | Pre-registered 10% noninferiority margin |
| Old-condition retention RMSE | 0.0355227695 | **≤ 0.0390750465** | Pre-registered 10% noninferiority margin |

The 10% unseen/retention margins operationalize the brief's preservation requirement before seeing P8 outcomes; they are not relaxations of a previously measured P8 result. H4 RMSE, direct/novel one-step RMSE, per-seed variability, matched-false-alarm detection, and resource costs are secondary but mandatory disclosures. A candidate failing any primary target is **redesign** rather than advance. **Reject** applies if useful candidates are unstable, depend on leakage/unfair information, or fail to offer a defensible improvement over P7 and persistence.

## Dataset and seed separation

1. **Original comparison matrix:** seeds `1, 7, 42`, length 256, exactly reproducing P7 information availability and splits. This matrix measures direct comparability and may guide development; it is not the sole final evidence.
2. **Development matrix:** additional deterministic seeds and longer episodes may be used for mechanism diagnosis and candidate selection. All such results remain visible, including failed approaches.
3. **Final held-out synthetic matrix:** seeds `1009, 20011, 30017, 40009, 50021`, length 512. These seeds are fixed here before candidate implementation/evaluation. Final thresholds and hyperparameters must be frozen using training/calibration/development data only.
4. Within each experiment, chronological source-training, normal-calibration, validation, and final-evaluation partitions must be explicit. Fault/deviation labels are evaluation-only. Fault sequences and unauthorized abnormal observations cannot update normal statistics or predictor weights.
5. Real-data recording/bearing identities will be audited before splitting. Source training, normal calibration, method selection, and final evaluation must be recording-disjoint where coverage permits. If independent-bearing validation is impossible with cached data, that blocker must be reported.

## Equal-information and metric contracts

- Every competing method receives the same observations, action history, health masks, chronological state, and authorized normal-learning samples.
- P7 and persistence remain controls. Direct transfer and no-weight-adaptation variants remain real-data controls.
- Multi-step rollout replays from the episode-start snapshot to the declared rollout index and then consumes predictions only. Independent tests must verify this initialization.
- Warm-up samples are excluded consistently from errors and detection metrics. Per-channel, per-context, per-seed, and aggregate results must be retained where relevant.
- Detection must also be compared at matched false-alarm operating points where the data support it. No best seed, best threshold, or best-only aggregate may be presented as the general result.
- Calibration coverage is empirical, not a distribution-free guarantee. Prediction error is not synonymous with unhealthy equipment.

## Resource and numerical contracts

For the reference configuration, the preferred candidate should retain no more than **16 KiB combined persistent/transient numerical array payload** and no more than **90 prediction multiply–accumulate operations** per observation, excluding explicitly reported one-off calibration. Exceeding either budget requires justification and is a hardware-feasibility failure even if statistical targets pass. All state, including calibration and detector state, must be counted.

The portable C implementation must match the float64 Python reference within **1e-12 maximum absolute error** on declared deterministic probes. Float32 and Q16.16 must be evaluated independently over short and extended sequences. Q16.16 targets **≤ 5e-3 maximum absolute prediction error** on the declared normalized envelope, with no unreported saturation, overflow, or non-finite state. Failure to meet a numerical target must be reported rather than hidden by changing tolerances afterward.

## Real-data and hardware decision requirements

Real-data adaptation must be compared against direct transfer and persistence at unchanged recording-level splits. Selective adaptation must be authorized by normal-only data and frozen rules. No passive dataset may be described as causal validation.

Software/host-C/fixed-point results do not establish MCU timing, FPGA timing, physical-device energy, medical safety, or physical safety. Advance concerns the research architecture only. Hardware feasibility requires a complete resource graph and numerical evidence; deployment requires later physical-device validation.
