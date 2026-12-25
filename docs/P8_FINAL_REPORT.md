# NeuroCore P8 final scientific decision report

## Decision: **Redesign**

P8 produced useful prediction, false-alarm, calibration, integration, and host-numerical improvements, but **no candidate met all seven frozen primary criteria**. The conservative auxiliary monitor met six and failed the decisive missed-deviation target. More sensitive sequential candidates reduced misses only by accepting excessive false alarms and/or prediction/calibration degradation. Under the pre-registered contract, any primary miss means **Redesign**.

This is not **Reject**: the candidates did not depend on test-label tuning or unauthorized fault adaptation, the conservative candidate offers a defensible improvement over P7 on six criteria, and the portable reference is a useful foundation for the next research iteration. It is not **Advance**: detection reliability is inadequate and real-data results are not uniform across datasets.

**Deployment remains unauthorized.** Host software and numerical results do not establish MCU/FPGA performance, physical energy, medical safety, or physical safety.

## 1. Immutable controls and evaluation contract

- NeuroCore P7: commit `6b233e77c332c06ec8591142c26aac01e4351b3a`, PR #9.
- PulseTech P7: commit `a3ba045e247b84d5ad7a7a122d71944b15804228`, PR #11.
- P8 work was isolated on `research/p8-reliable-predictive-intelligence` in independent NeuroCore/PulseTech worktrees based on those heads.
- Final held-out seeds: `1009, 20011, 30017, 40009, 50021`; episode length 512; nine candidates plus P7 controls; expanded stress scenarios enabled.
- Thresholds and candidates were frozen before the final run. Final results did not trigger threshold or candidate changes.
- Physical prediction and auxiliary detection prediction are separate outputs and metrics. Coverage refers to the auxiliary predictor unless explicitly stated otherwise.

The dated targets and metric semantics are preserved in [P8 acceptance criteria](P8_ACCEPTANCE_CRITERIA.md).

## 2. Final held-out results

Values are means over the five frozen seeds. **Bold conservative values pass their individual target; its missed-deviation value fails.**

| Candidate | False alarm < .05 | Missed < .40 | Coverage error < .10 | H8 ≤ .117141829 | Updates ≤ .40 | Unseen ≤ .061540184 | Retention ≤ .039075047 | All pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Global RMS | 0.341321 | 0.457256 | 0.247658 | 0.135474 | 0.214221 | 0.082691 | 0.022377 | No |
| Global MAD | 0.346405 | 0.458472 | 0.293685 | 0.134648 | 0.211029 | 0.079899 | 0.022377 | No |
| Entity MAD | 0.355259 | 0.456092 | 0.293539 | 0.135955 | 0.207433 | 0.081426 | 0.022377 | No |
| Unsigned sequential | 0.414814 | **0.379785** | 0.293539 | 0.135121 | 0.202641 | 0.082194 | 0.022377 | No |
| Signed CUSUM | 0.403822 | **0.389300** | 0.293539 | 0.125495 | 0.221815 | 0.071465 | 0.022377 | No |
| Conservative auxiliary | **0.040786** | **0.770478 (fail)** | **0.020175** | **0.094144** | **0.295360** | **0.046947** | **0.022377** | **No** |
| Sensitive auxiliary | 0.086393 | 0.678101 | **0.016205** | **0.094395** | **0.286978** | **0.047263** | **0.022377** | No |
| Normal-only conformal | **0.040786** | **0.770478 (fail)** | **0.018344** | **0.094144** | **0.295360** | **0.046947** | **0.022377** | No |
| 50% tradeoff | 0.225653 | 0.411779 | **0.092013** | 0.124198 | 0.237802 | 0.074379 | 0.022377 | No |

Every candidate passed the preferred reference resource budget. Pooled detection rates were close to the seed means (for example conservative pooled FA **0.04078347**, pooled missed **0.77048694**), so unequal episode counts do not explain the decision.

![Final acceptance results](../reports/p8/figures/p8_final_acceptance.png)

### Conservative per-seed disclosure

| Seed | False alarm | Missed | Coverage error | H8 | Updates | Unseen | Retention |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1009 | 0.030914 | 0.723626 | 0.027353 | 0.125395 | 0.277445 | 0.035371 | 0.025240 |
| 20011 | 0.068456 | 0.734421 | 0.002449 | 0.066682 | 0.312000 | 0.048371 | 0.018833 |
| 30017 | 0.014745 | 0.842963 | 0.036563 | 0.080086 | 0.282565 | 0.040732 | 0.020683 |
| 40009 | 0.038874 | 0.815476 | 0.022340 | 0.119950 | 0.285429 | 0.029913 | 0.023382 |
| 50021 | 0.050938 | 0.735905 | 0.012170 | 0.078607 | 0.319361 | 0.080349 | 0.023747 |

Every seed fails the missed-deviation target. Some also exceed individual FA, H8, or unseen limits; the frozen decision uses aggregates but does not hide this variability. Conservative descriptive mean ± 1.96·SE intervals include FA `[0.022994, 0.058577]`, missed `[0.722529, 0.818427]`, H8 `[0.070805, 0.117483]`, and unseen `[0.029523, 0.064371]`. These are descriptive five-seed intervals, not confirmatory population guarantees.

![Conservative per-seed results](../reports/p8/figures/p8_conservative_seeds.png)

### Matched-false-alarm description

Post-hoc operating curves were computed only for disclosure, never threshold selection. For the conservative candidate, mean results across final seeds were:

| Requested FA | Mean observed FA | Mean missed deviation |
|---:|---:|---:|
| 0.010 | 0.010733 | 0.866117 |
| 0.025 | 0.025490 | 0.809094 |
| 0.050 | 0.050979 | 0.730106 |
| 0.100 | 0.100617 | 0.562021 |

Even descriptively moving to a 10% false-alarm point leaves misses above 56%. Retuning the final threshold is therefore not a defensible solution. Full per-candidate/per-seed curves are in `synthetic_final.json` and independently averaged in `independent_audit.json`.

## 3. Expanded stress and ablation evidence

### P8 conservative stress scenarios

| Scenario | Mean FA | Mean missed | Mean coverage error |
|---|---:|---:|---:|
| Extended normal | 0.134365 | not applicable | 0.044223 |
| Legitimate transition | 0.005222 | not applicable | 0.045745 |
| Sensor bias | 0.000000 | 0.995528 | 0.048616 |
| Sensor drift | 0.000000 | 0.990683 | 0.046040 |
| Gradual deviation | 0.045722 | 0.840363 | 0.029344 |
| Combined disturbance | 0.000000 | 0.974275 | 0.037395 |
| Low noise | 0.000000 | not applicable | 0.050000 |
| High noise | 0.164642 | not applicable | 0.077079 |
| Variable action delay | 0.000000 | not applicable | 0.050000 |

The conservative monitor is insensitive to sensor bias/drift and combined disturbances, while extended normal and high-noise conditions produce excess alarms. Good aggregate coverage does not imply reliable class-specific detection.

![Expanded stress scenarios](../reports/p8/figures/p8_expanded_conservative.png)

### Preserved P7 mechanism ablations

| P7 variant | Unseen RMSE | H8 RMSE | Update frequency | Interpretation retained in P8 |
|---|---:|---:|---:|---|
| Full P7 | 0.055946 | 0.111564 | 0.321960 | Immutable physical control |
| No event gate | 0.059309 | 0.110273 | 0.987772 | Slight H8 gain is not worth ~3.07× updates for the resource hypothesis |
| No health mask | 0.087390 | 0.154055 | 0.313886 | Worse prediction; misses every labeled deviation |
| No transfer | 0.418435 | 0.299279 | 0.677896 | Shared/local transfer is essential in this benchmark |
| No timescales | 0.339013 | 0.318114 | 0.604547 | Multi-timescale state is essential |
| No action delays | 0.054179 | 0.118545 | 0.301635 | Slight one-step gain, worse H8 |

P8 candidates themselves are calibration/detection ablations around the same physical control: RMS versus MAD, global versus entity scale, instantaneous versus sequential/CUSUM evidence, physical/persistence blend weights, and static versus empirical intervals. None justified adding a larger ensemble or KNN OOD model.

## 4. What the forensic investigation established

Controlled diagnostics isolated a system interaction rather than a single defective threshold:

- Lag-1 residual correlations were commonly **0.45–0.93**, violating naive independent-sample calibration intuitions.
- Abnormal learning can destroy surprise; prediction error is not proof of health.
- Dropout uncertainty growth was not the dominant calibration failure.
- Longer horizons did not establish healthy equipment.
- Static/sequential robust rescoring moved the FA/miss operating point but did not jointly satisfy the contract.
- The P7 physical predictor, auxiliary detection predictor, evidence, learning authorization, and diagnostics had to be separated explicitly.

The complete experiments and residual/channel/context/warm-up/dropout/drift analysis are in [P8 calibration forensics](P8_CALIBRATION_FORENSICS.md) and `reports/p8/calibration_forensics.json`. Established methods and rejected complexity are documented in [P8 prior art and design](P8_PRIOR_ART_AND_DESIGN.md); no novelty is claimed for MAD, EWMA, CUSUM, NLMS, conformal prediction, selective prediction, or fixed-point arithmetic.

## 5. Real-data transfer and adaptation

### CWRU

Context-only calibration achieved balanced accuracy **0.991525**, FA **0.016949**, missed **0**, normal coverage **0.992938**, but normal physical RMSE remained poor at **5.120562**. Selective weight adaptation achieved balanced accuracy **0.975628** and better normal RMSE **1.120824**. Thus context calibration was more useful for fault separation than weight adaptation, not for accurate normal prediction. Direct P7 balanced accuracy was **0.923182** with normal RMSE **5.694680**; persistence balanced accuracy was **0.650390**.

### Paderborn

Direct P7 remained strongest at balanced accuracy **0.986067**, FA **0.025410**, missed **0.002456**. Context-only calibration reached **0.977134**, FA **0.043548**, missed **0.002183**. The conservative auxiliary missed **0.753342**; sensitive evidence reduced misses to **0.018281** but FA rose to **0.056452**. Selective adaptation under the conservative monitor missed **0.700136**. No candidate is a universal improvement across datasets.

CWRU bearing identities are unavailable. Paderborn K001 overlaps source and target. Recording-disjoint results are therefore **not independent-bearing validation**. Passive recordings provide no causal action-effect evidence.

Full identity/split/normalization audits and class-specific coverage: [P8 real-data report](P8_REAL_DATA_REPORT.md), `reports/p8/real.json`, and the figure below.

![Real-data transfer](../reports/p8/figures/p8_real_transfer.png)

## 6. Hardware reference and numerical evidence

The conservative reference accounts for **7,344 B** combined persistent/transient numerical arrays before expanded sessions and **34 prediction MACs**, plus **30 MACs when an update triggers**. This is within the 16 KiB/90-MAC preferred budget. Generic Python sessions grow with opened scenarios; production session eviction/pooling and full firmware RAM/Flash remain unmeasured.

| Numerical check | Observed result | Contract |
|---|---:|---|
| Host C float64 vs scalar Python: physical/auxiliary/evidence max error | **0.0 / 0.0 / 0.0** | ≤ 1e-12, pass |
| Float32 vs float64 physical prediction, 2,000 steps | **1.4088385872e-7** | disclosed |
| Q16.16 vs float64, trained conservative, short 256 | **0.0000653758390** | ≤ 0.005, pass |
| Q16.16 vs float64, trained conservative, full 2,000 | **0.0001378840496** | ≤ 0.005, pass |
| Trained Q16 saturations / int64 overflows / update mismatches | **0 / 0 / 0** | pass |
| Host C Q16 vs Python Q16: physical/auxiliary/evidence max error | **0.0 / 0.0 / 0.0** | exact declared-probe match |
| Host C state sizes | **680 B float64; 368 B Q16** | single fixed C state, not full Python model |

The independent adverse random-model stress remains a failure: first update decision mismatch at zero-based step **1705**, maximum prediction error **0.06667607853931654** over 2,000 steps, finite state, and no counted saturation/overflow. This is why the NeuroCore suite has one strict xfail and why arbitrary-model long-run Q16 stability is not claimed.

Current Q16 nonlinear helpers still use host floating-point/libm around quantized state. There was no gcc/clang/ARM cross-compiler, firmware build, physical MCU/FPGA execution, target timing, or energy measurement. MSVC 14.41 host compilation and execution only are claimed.

The component graph, operations/state/ranges/precision/parallelism, MCU/FPGA/mixed-signal suitability, and neuromorphic gains/losses are in [P8 hardware architecture](P8_HARDWARE_ARCHITECTURE.md).

![Numerical verification](../reports/p8/figures/p8_numerics.png)

## 7. Integration and NeuroSafe boundary

Versioned observation and diagnostic JSON schemas define timestamps, event/entity/context/session identity, action history, health/missing data, horizons, physical and auxiliary predictions, uncertainty, evidence, authorization, checkpoints, and resources. `control_authority` is `none_advisory_only`; energy is `not_measured`.

Unchanged NeuroSafe passed **702 tests, 2 skipped, 10 subtests** against the P8 core. No NeuroSafe source was modified. This is software compatibility evidence only and does not establish medical or physical safety.

Contract: `../../NeuroCore-P8/docs/P8_INTEGRATION_CONTRACT.md` and `../../NeuroCore-P8/contracts/machinepulse-p8-*.schema.json` in the NeuroCore worktree/repository.

## 8. Independent verification and corrected finding

The independent audit recomputed every final aggregate and acceptance check, verified resource budgets, exercised chronological rollout and checkpoint continuation, and dynamically attempted fault-region learning:

- Rollout initialization squared-error difference: **0.0**.
- Fault calibration episode rejected: **yes**.
- Fault learning requests: **22**; authorizations: **0**.
- Shared weights, adapter weights/variance, scale, quantile, and threshold unchanged across those fault requests: **yes**.
- JSON checkpoint next-step auxiliary prediction, intervals, evidence, alarm, and abstention: **exact match**.
- All nine candidates failed at least one primary target; all passed reference resource budgets.

One latent real-data metric defect was found and corrected: missing channels could be counted as covered and all-missing samples could enter counts. Cached real target episodes use all-ones health masks, so the saved numerical results were unchanged; a regression test was added and real artifacts regenerated. Full PulseTech tests then passed **71, 1 skipped**.

| Verification | Actual result |
|---|---|
| NeuroCore full tests | **70 passed, 1 strict xfailed** |
| PulseTech full tests after audit correction | **71 passed, 1 skipped** |
| Unchanged NeuroSafe against P8 | **702 passed, 2 skipped, 267 warnings, 10 subtests passed** |
| NeuroCore Ruff | **All checks passed** |
| PulseTech Ruff, including audit/figure/verification scripts | **All checks passed** |
| `pip check` | **No broken requirements found** |
| Figure inspection | **All six PNGs visually inspected; labels, limits, and limitations readable** |

Environment: Python **3.12.16**, NumPy **2.5.5**. PyWavelets metadata remains **1.10.0** while runtime `pywt.__version__` is **1.8.0**; this discrepancy is unresolved although tests and `pip check` pass. `PySide6`, `torch`, `snntorch`, and `lava` are absent; `nengo` and `brian2` are present but were not needed for P8. No additional framework was integrated merely to claim a neuromorphic result.

Machine-readable evidence: `reports/p8/test_results.json` and `reports/p8/independent_audit.json`.

## 9. Research and funding disposition

The next defensible direction is **context/dependence-aware diagnostic redesign**, not further final-seed threshold tuning and not immediate spiking/analog conversion. Priorities are:

1. Dependence-aware block/session calibration with pre-registered, independent-unit evaluation.
2. A stable diagnostic reference separated from adapting physical weights to preserve fault contrast.
3. Recording/bearing/physical-unit-disjoint data and controlled action experiments.
4. Decision-margin-aware quantization and bounded nonlinear approximations addressing the adverse Q16 divergence.
5. MCU-first measured latency/energy, followed by small FPGA comparisons only at matched task quality.

The [university research and funding proposal](P8_RESEARCH_PROPOSAL.md) includes actual P6–P8 evidence, established/open contributions, staged exit criteria, laboratory requirements, minimum/preferred BOM without prices, publication directions, and IP/prior-art constraints. The [research roadmap](P8_RESEARCH_ROADMAP.md) defines twelve-month and three-year programs with go/no-go criteria.

## 10. Reproduction

From `.worktrees/PulseTech-P8` in the restored workspace:

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="../NeuroCore-P8/src;src"
PY="C:/Users/My PC/OneDrive/Documents/Kimi/Workspaces/PulseTech/NeuroCore/.venv/Scripts/python.exe"

# Complete application tests and lint
"$PY" -m pytest -q
"$PY" -m ruff check src tests \
  scripts/generate_p8_figures.py scripts/audit_p8.py scripts/build_p8_verification.py

# Frozen final evaluation; do not tune candidates after reading this output
"$PY" -m machinepulse.industrial.experiment_p8 \
  --seeds 1009,20011,30017,40009,50021 --length 512 --expanded \
  --output reports/p8/synthetic_final.json

# Cached real-data transfer (paths used in this workspace)
"$PY" -m machinepulse.industrial.experiment_p8_real \
  --cwru-root "C:/Users/My PC/OneDrive/Documents/Kimi/Workspaces/PulseTech/PulseTech/.cache/cwru-np" \
  --paderborn-root "C:/Users/My PC/OneDrive/Documents/Kimi/Workspaces/PulseTech/.forensics/datasets/Paderborn" \
  --output reports/p8/real.json

# Python/host-C numerical comparison using the built host driver
"$PY" -m machinepulse.industrial.experiment_p8_numerics \
  --driver "../NeuroCore-P8/build/p8/p8_host_driver.exe" \
  --steps 2000 --output reports/p8/numerics.json

# Independent audit, figures, and verification manifest
"$PY" scripts/audit_p8.py
"$PY" scripts/generate_p8_figures.py
"$PY" scripts/build_p8_verification.py
```

NeuroCore tests from `.worktrees/NeuroCore-P8`:

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH=src
"$PY" -m pytest -q
"$PY" -m ruff check src tests
```

Unchanged NeuroSafe tests must run from the `NeuroSafe` repository root with `PYTHONPATH` pointing to the absolute P8 NeuroCore `src` followed by NeuroSafe's `src`; this preserves its relative `config/live_eeg.json` lookup.

## Deliverable index

- [Calibration forensics](P8_CALIBRATION_FORENSICS.md)
- [Prior art and design decisions](P8_PRIOR_ART_AND_DESIGN.md)
- [Acceptance contract](P8_ACCEPTANCE_CRITERIA.md)
- [Real-data transfer report](P8_REAL_DATA_REPORT.md)
- [Hardware architecture/resource report](P8_HARDWARE_ARCHITECTURE.md)
- [University research/funding proposal](P8_RESEARCH_PROPOSAL.md)
- [Twelve-month and three-year roadmap](P8_RESEARCH_ROADMAP.md)
- Machine-readable synthetic, real, numerical, forensic, audit, and test artifacts under `reports/p8/`
- Portable references and integration schemas in the NeuroCore P8 repository
