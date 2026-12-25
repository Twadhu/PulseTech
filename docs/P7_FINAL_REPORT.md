# P7 final evidence report

## Decision

**Advance `EventPredictiveMemory` as a research candidate; do not deploy it and do not merge the historical P6 pull requests.**

P7 answers the narrow engineering question positively on the completed synthetic matrix: with identical observations, delayed-action features, health masks, and normal-only training, it used fewer learning updates than the adaptive controls while improving unseen-condition and eight-step prediction. The result is not a production endorsement. One-step persistence remains better, the event-gate ablation has slightly lower H8 error, direct real-data transfer is stronger than normal-only adaptation for fault scoring, CWRU direct normal prediction is poor, and P7's synthetic false-alarm/calibration results require redesign.

No causal action-effect claim is made from CWRU or Paderborn passive recordings. No energy saving is claimed: `energy = not_measured`.

## Immutable baseline and scope

P7 branches were created independently from these exact commits:

| Repository | P6 base commit | P7 branch |
|---|---|---|
| NeuroCore | `6b56e271e8b8cfda954ad0be1a803051e2d5241d` | `research/p7-event-predictive-memory` |
| PulseTech | `bf77ad77340c3478a7a1cbb0a349968af501f66e` | `research/p7-event-predictive-memory` |

P6 source and PRs #5/#6/#7 were not merged or rewritten. NeuroSafe remained unchanged at `4dbe90878cef349a34aab176063489ffa300d3b5` on `feature/p3-temporal-neural-perception`; it was tested against the P7 core through `PYTHONPATH` only.

## P6 forensic reproduction

The unchanged P6 processing/evaluation path reproduced the prior negative results exactly:

| Dataset | Balanced accuracy | Missed faults | Persistent deviation windows |
|---|---:|---:|---:|
| CWRU | 0.5129448424 | 0.9656357388 | 0 |
| Paderborn | 0.4991558880 | 0.9533011272 | 0 |

Recording names were used as P6 context keys, partitioning all learned state by recording. Target recordings therefore received fresh zero-initialized states, zero target learning updates, and artificial initial zero surprises. Independent defects also remained: medium/slow state did not affect predictions, surprise was magnitude-dominated, updates used absolute targets rather than residuals, and zero-health observations could train and enter temporal state. These findings reject P6 as evidence of useful physical intelligence but do not falsify action-conditioned prediction generally.

Full evidence: [P6 forensic audit](P6_FORENSIC_AUDIT.md) and [machine-readable reproduction](../reports/p7/p6_forensic_reproduction.json).

## Prior art and falsifiable gap

Twelve research rounds covered forward models, adaptive identification, intermittent observations, event-triggered learning, continual learning, predictive coding, local spiking plasticity, model-based robotics, neuromorphic deployment, uncertainty calibration, and sensor-fault isolation. The components are established; P7 claims no global algorithmic novelty.

The tested question was whether shared weights plus persistent entity/context residual adapters, session-local temporal state, health-masked residual updates, and event gating provide a useful accuracy/update trade-off under equal-information controls. Rejection rules were declared before the final comparison.

Full sources and hypotheses: [P7 prior art and gap](P7_PRIOR_ART_AND_GAP.md).

## Implemented mechanism

`EventPredictiveMemory` implements:

- a shared linear readout and bounded entity/context residual adapters;
- session-local fast/medium/slow states and delayed action taps;
- health-masked residual NLMS and empirical per-channel residual variance;
- event-gated learning, dropout-streak uncertainty growth, and bounded weights;
- deterministic JSON checkpoints with entity/context/session state;
- finite nondecreasing timestamps, event identifiers, and operation/resource reports.

A new session resets transient state without erasing its persistent adapter. A new context retains the shared readout. Zero-health samples cannot update weights/variance or inject raw observations into temporal state. The P6 `ActionPhysicalPredictionCircuit` remains unchanged.

Architecture and equations: [P7 architecture](../../NeuroCore-P7/docs/P7_EVENT_PREDICTIVE_MEMORY.md).

## Synthetic benchmark

### Evaluation contract

The environment contains three entities, four load conditions, nonlinear dynamics, entity-specific delays/gains, drift, dropout bursts, unseen entities/conditions, old-condition return tests, and labeled process deviations. Source training uses normal data only. Every adaptive control receives the same features and health information. Seeds are **1, 7, 42**, with **256** training steps per episode.

Multi-step rollout begins by replaying chronological history from the episode-start snapshot to the declared rollout index, then consumes predictions only. A regression test checks the initial rollout state. An earlier end-of-episode rollout artifact was invalid and is not included or cited.

### Main results

Values are means across the three seeds. RMSE is in normalized synthetic units; update frequency is the fraction of eligible observations that train.

| Model | Unseen one-step RMSE | Novel RMSE | Retention RMSE | H1 RMSE | H4 RMSE | H8 RMSE | Update frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence | **0.036807** | **0.025015** | 0.040557 | **0.034716** | 0.079542 | 0.156834 | 0 |
| Unchanged P6 | 0.889194 | 0.057401 | 3.619568 | 0.872006 | 335.926886 | 905882.899759 | 0.979597 |
| Equal-feature NLMS | 0.090009 | 0.108093 | 0.147988 | 0.100220 | 0.158523 | 0.217575 | 0.987772 |
| Equal-feature RLS | 0.082122 | 0.108093 | 0.147988 | 0.093969 | 0.151118 | 0.208707 | 0.987772 |
| Compact tanh MLP | 0.089611 | 0.082617 | 0.081320 | 0.067725 | 0.091687 | 0.149020 | 0.987772 |
| Compact LIF reservoir | 0.564787 | 0.546313 | 0.578935 | 0.706352 | 0.679005 | 0.512683 | 0.987772 |
| **P7** | **0.055946** | **0.061240** | **0.035523** | **0.048000** | **0.072940** | **0.111564** | **0.321960** |

Bold P7 values denote best adaptive-model results, not superiority to persistence on every metric. Persistence remains best for direct one-step/novel prediction and H1. P7 has the lowest H4/H8 error among all listed models and lower unseen RMSE than every adaptive control, with approximately one-third of their updates. These are three-seed descriptive results, not evidence of statistical significance over a broad benchmark suite.

### Detection and calibration weakness

| Model | Novel false-alarm rate | Missed-deviation rate | Calibration coverage error |
|---|---:|---:|---:|
| Persistence | 0.008982 | 0.881878 | 0.044709 |
| P7 | 0.115000 | 0.731258 | 0.255510 |
| Compact LIF reservoir | 0.024252 | 0.753009 | 0.025449 |

P7's missed-deviation rate is lower than persistence, but its false-alarm and calibration errors are materially worse. Calibration is therefore a required redesign target, not a resolved feature.

### Ablations

| Variant | Unseen RMSE | H8 RMSE | Update frequency | Interpretation |
|---|---:|---:|---:|---|
| Full P7 | 0.055946 | 0.111564 | 0.321960 | Reference |
| No event gate | 0.059309 | **0.110273** | 0.987772 | Slightly better H8, but about 3.07× the updates |
| No health mask | 0.087390 | 0.154055 | 0.313886 | Worse prediction; also misses every labeled deviation |
| No transfer | 0.418435 | 0.299279 | 0.677896 | Strongly worse transfer and calibration |
| No timescales | 0.339013 | 0.318114 | 0.604547 | Strongly worse prediction and retention |
| No action delays | **0.054179** | 0.118545 | 0.301635 | Slightly better one-step error, worse H8 |

The event gate meets the declared resource hypothesis but is not an unconditional accuracy improvement. The health mask improves prediction but does not by itself establish better detection: the no-mask variant's low false-alarm rate accompanies a 1.0 missed-deviation rate. Delay taps help multi-step prediction; their one-step benefit is not supported.

Full rows, standard deviations, resource values, and host timings are in [summary.json](../reports/p7/summary.json) and [synthetic.json](../reports/p7/synthetic.json).

![Synthetic comparison](../reports/p7/synthetic_comparison.png)

![P7 ablations](../reports/p7/ablations.png)

## Real cached-data validation

Training and normalization use normal source recordings only. Fault labels and fault sequences are never used for adaptation. `P7 direct` performs no target adaptation; `P7 adaptation` learns only from first-half normal target recordings. Persistence receives its own normal-source threshold.

| Dataset/method | Balanced accuracy | Normal prediction RMSE | Normal-target updates |
|---|---:|---:|---:|
| CWRU P7 direct | **0.923182** | 5.694680 | 0 |
| CWRU P7 adaptation | 0.884774 | 1.232762 | 38/118 = 0.322034 |
| CWRU persistence | 0.650390 | **1.102564** | 0 |
| Paderborn P7 direct | **0.986067** | **0.783511** | 0 |
| Paderborn P7 adaptation | 0.983065 | 0.822019 | 220/620 = 0.354839 |
| Paderborn persistence | 0.543220 | 1.215461 | 0 |

Direct shared transfer is strong for anomaly/fault scoring relative to persistence. Adaptation is not consistently beneficial: it reduces CWRU normal RMSE but lowers balanced accuracy and remains worse than persistence on RMSE; on Paderborn it slightly lowers balanced accuracy and increases normal RMSE relative to direct transfer. CWRU direct normal RMSE is especially poor despite high fault-separation accuracy.

CWRU source and target RPM recordings are disjoint. Paderborn reuses K001 across source and target, so it validates condition transfer, not independent-bearing generalization. Neither dataset supplies controlled interventions; `action_effect_prediction = not_evaluated_passive_recordings`.

Raw results: [CWRU](../reports/p7/real-cwru.json) and [Paderborn](../reports/p7/real-paderborn.json).

![Real-data validation](../reports/p7/real_validation.png)

## Hypothesis disposition

| Hypothesis | Disposition | Observed basis |
|---|---|---|
| H1: event gating reduces updates without a material multi-step penalty | Supported for this matrix | 0.321960 vs 0.987772 update frequency; H8 0.111564 vs 0.110273 without the gate |
| H2: shared/local transfer helps unseen conditions | Supported | Full P7 unseen 0.055946 vs no-transfer 0.418435 |
| H3: health masking protects adaptation/detection | Supported for prediction; detection remains unresolved | Unseen/H8 improve, but false alarms/calibration are weak overall |
| H4: old-condition memory limits interference | Supported descriptively | Retention RMSE 0.035523; retention ratio 1.363999, with three-seed variance |
| H5: real normal-dynamics transfer is useful | Mixed | Direct scoring improves over persistence; adaptation and normal prediction do not consistently improve |

## Hardware and resource estimate

For the completed synthetic configuration, P7's float64 NumPy array payload is **2,816 B persistent + 3,248 B transient = 6,064 B**. Prediction uses **30 multiply–accumulate operations**, plus vector additions, two tanh evaluations, EMA/state updates, and health/variance logic. A triggered update uses a 15×2 outer product and normalization/clipping; only about 32.20% of eligible synthetic observations trigger.

| Model | Persistent array bytes | Transient array bytes |
|---|---:|---:|
| P7 / equal-feature NLMS | 2,816 | 3,248 / 2,800 |
| RLS | 22,616 | 2,800 |
| Compact MLP | 19,360 | 2,800 |

These are live NumPy array payloads, not complete firmware footprints. Python latency is not MCU latency. Fixed-point equivalence, FPGA/Loihi mappings, cycles, memory overhead, and energy were not measured. A Q16.16 implementation is only a proposal requiring saturation and numerical-equivalence tests.

Details: [hardware estimate](P7_HARDWARE_ESTIMATE.md).

## NeuroSafe compatibility and non-interference

P7 supplies advisory prediction, uncertainty, surprise, and update diagnostics only. It has no control-authorization output. Subject/context/session mappings and health/timestamp contracts are documented; passive EEG correlations cannot be relabeled as causal actions. CSP/LDA, SafetyGate, wheelchair behavior, and robot control were not changed.

The unchanged NeuroSafe suite passed against the P7 core: **702 passed, 2 skipped, 10 subtests passed**, with 267 third-party deprecation warnings. No NeuroSafe files were modified.

Contract: [NeuroSafe compatibility](P7_NEUROSAFE_COMPATIBILITY.md).

## Verification and environment

| Check | Result |
|---|---|
| NeuroCore P7 full tests | **61 passed** |
| NeuroCore Ruff | Passed |
| PulseTech full tests after dependency installation | **55 passed, 1 skipped** |
| PulseTech Ruff | Passed |
| Unchanged NeuroSafe against P7 core | **702 passed, 2 skipped, 10 subtests passed** |
| Focused P7 benchmark tests | **10 passed** |
| `pip check` | No broken requirements |
| Figure inspection | All three PNGs readable; labels/legends present and values consistent with the reports |

The PulseTech skip is the optional PySide6 Studio UI module. Environment: Python **3.12.16**, NumPy **2.5.5**, SciPy **1.18.1**, scikit-learn **1.10.0**, Matplotlib **3.11.2**, pytest **9.2.0**, Ruff **0.17.8**. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is required because Nengo's pytest hook is incompatible with pytest 9.

PyWavelets was the only observed missing test dependency and was installed. Its distribution metadata reports **1.10.0**, but `pywt.__version__` and `pywt/version.py` still report **1.8.0**, including after a clean `--force-reinstall --no-deps`; this environment/package discrepancy remains recorded. Wavelet execution and the complete tests pass. Optional `PySide6`, `torch`, and `snntorch` are absent; P7 does not require them, and no additional optional packages were installed.

Machine-readable verification: [test_results.json](../reports/p7/test_results.json).

## Reproduction

From `.worktrees/PulseTech-P7` in the restored workspace, using the restored NeuroCore virtual environment:

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="../NeuroCore-P7/src;src"
PY="C:/Users/My PC/OneDrive/Documents/Kimi/Workspaces/PulseTech/NeuroCore/.venv/Scripts/python.exe"

"$PY" -m pytest -q
"$PY" -m ruff check src tests
"$PY" -m machinepulse.industrial.experiment_p7 \
  --seeds 1 7 42 --length 256 --output reports/p7/synthetic.json
"$PY" -m machinepulse.industrial.experiment_p7_real \
  --cwru-root /path/to/cwru --paderborn-root /path/to/paderborn \
  --dataset cwru --output reports/p7/real-cwru.json
"$PY" -m machinepulse.industrial.experiment_p7_real \
  --cwru-root /path/to/cwru --paderborn-root /path/to/paderborn \
  --dataset paderborn --output reports/p7/real-paderborn.json
"$PY" -m machinepulse.industrial.experiment_p7_report
```

NeuroCore verification from `.worktrees/NeuroCore-P7`:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
"C:/Users/My PC/OneDrive/Documents/Kimi/Workspaces/PulseTech/NeuroCore/.venv/Scripts/python.exe" -m pytest -q
```

NeuroSafe non-interference verification from restored `NeuroSafe`:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH="C:/Users/My PC/OneDrive/Documents/Kimi/Workspaces/PulseTech/.worktrees/NeuroCore-P7/src;src" \
"C:/Users/My PC/OneDrive/Documents/Kimi/Workspaces/PulseTech/NeuroCore/.venv/Scripts/python.exe" -m pytest -q
```

The P6 reproduction entry point is `experiments/reproduce_p6.py`. It expects the restored CWRU/Paderborn data layout, does not modify P6 source, and writes workspace forensic results.

## Required next research, not deployment

1. Redesign and independently validate surprise calibration and false-alarm control across more seeds and held-out normal conditions.
2. Determine when normal-only adaptation helps or harms; retain direct transfer as a control and add independent-bearing/recording validation.
3. Expand seeds and confidence analysis, then test event thresholds under drift and longer dropouts.
4. Validate fixed-point numerical behavior and measure actual target-device cycles, RAM/flash, latency, and energy before making efficiency claims.
5. Keep all actuator/SafetyGate integration outside this candidate until separate causal, safety, and hazard validation exists.
