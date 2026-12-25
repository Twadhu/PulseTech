# NeuroCore / MachinePulse P8.3 — Active Physical Intelligence

## Decision: **Additional physical information required**

Active excitation can increase projected fault information and reduce conditioning, but the tested mechanisms do not achieve reliable diagnosis. Fixed multisine excitation is more consistently informative than the nominal optimized design. No configuration meets the P8 false-alarm and missed-deviation targets. The result is simulation-only and does not justify deployment, physical intervention, or hardware-efficiency claims.

Baselines were exactly NeuroCore `d4efad668c08187590be338da40b71bea06e7530` and PulseTech `f79e22381998988cfbfbaabb5ea3e215d9503de5`. P11 `4ebdfa30569190d9158ffaff676ef02e1c322a65` was inspected for rank-aware identification, ambiguity, and virtual-intervention boundaries. Earlier worktrees, Copilot branches, NeuroSafe, and the P8.2 Q16 gate were not modified.

## 1. Remaining mathematical bottleneck

For fixed context, the observation-only residual has local sensitivities

```
Jc(t) = kc*x(t),  Jd(t) = kd*x(t),  Jb(t) = k0.
```

For every input trajectory,

```
Jc Δc + Jd Δd = x(t) (kc Δc + kd Δd).
```

Thus `(Δc,Δd,Δb)=(1,-kc/kd,0)=(1,-0.5,0)` remains in the nullspace even under active excitation. The P8.3 active observation-only matrix remains rank **2/3**. Adding measured load gives rank **3/3**; adding load and an independent reference retains rank **3/3** and provides direct primary/reference consistency. Excitation cannot repair this structural ambiguity. A known, independently varying load trajectory could also break the collinearity, but that information is absent in fixed-context episodes.

The separate P8.2 bias/equilibrium counterexample remains applicable: an input/equilibrium shift can reproduce a sensor offset exactly. Neither excitation nor a local full-rank Jacobian proves global identifiability.

The remaining practical problems are weak projected fault sensitivity, finite measurement noise, errors-in-variables in one-step velocity differences, delayed/incomplete load and reference measurements, correlated disturbances, and model mismatch. Parameter scaling and nuisance elimination address numerical weakness, not missing physics or noisy regressors.

## 2. Selected mechanism

Let `J=[Jn,Jd]`, where nuisance parameters are mass, damping, and gain and `d` is spring degradation relative to a fitted normal model. With whitened residuals, eliminating nuisance parameters gives

```
P⊥Jd = Jd - Jn(Jn'Jn)^+Jn'Jd
Id = Jd'P⊥Jd = Jd'Jd - Jd'Jn(Jn'Jn)^+Jn'Jd
bd = Jd'P⊥r.
```

The profiled estimate and one-sided standardized evidence are

```
δhat = bd/Id,  z = max(0,bd/sqrt(Id)),  Id > 0.
```

The online implementation stores exponentially weighted normal equations

```
A ← λA + J'J,  b ← λb + J'r,  λ=0.90,
```

and computes the same Schur quantities using a fixed **3×3 LDL′ solve**, without online SVD, QR, or eigendecomposition. Sensor consistency retains the P8.2 two-channel EWMA with `α=0.10`. The information gate is the normal-calibration q10 per entity, with pooled-normal fallback for entity C. Component thresholds and the fused maximum-score threshold are normal-calibration p95. Fault abstentions count as misses.

Outputs distinguish physical degradation, sensor abnormality, combined disturbance, healthy/ambiguous, insufficient excitation, and insufficient information. Learning authorization requires sufficient information and no alarm; it is an output signal only, and safe online adaptation was not exercised.

A reliable local test requires nonzero fault information after nuisance elimination and enough noncentrality, approximately `δ²Id`, relative to the calibrated decision threshold. Zero or nuisance-collinear position excitation gives `Id=0`; more thresholds cannot create the missing information.

## 3. Constrained experimental design

The offline objective is

```
u* = argmax Id(u)
subject to RMS(u)=RMS(upassive), duration unchanged,
         |u| bounded by the passive protocol,
         nominal |x|≤2.5 and |v|≤3.5.
```

Because every candidate is normalized to unit RMS before paired scaling, energy cost is constant and is not given a fictitious tuning weight. Candidates violating nominal state limits are rejected. The fixed conventional active control uses frequencies `(0.11,0.31)` rad/sample. The optimized control searches a small two-sine grid over six frequencies and two phases using only nominal entity/context physics. No fault labels, future measurements, or evaluation trajectories select the waveform.

Development seed 1 selected `P8_3_profile_optimized` because it had the lowest development primary sample miss rate, **0.660920**, still far above target. This weak development result is preserved. Fresh seeds `9103,10103,11117` were run only after freezing the algorithm, thresholds, and candidate.

## 4. Information and passive/active identification

Fresh three-seed means on normal calibration/unseen data:

| Mode | Entity | Projected fault information/sample | Gain vs passive | Minimum singular value | Condition number |
|---|---|---:|---:|---:|---:|
| Passive | A | 3.4623e-6 | 1.00× | 0.003565 | 660.68 |
| Fixed multisine | A | 3.2096e-5 | **9.27×** | 0.032148 | 526.17 |
| Optimized | A | 2.4748e-6 | 0.71× | 0.003022 | 747.67 |
| Passive | B | 1.8833e-5 | 1.00× | 0.025740 | 293.85 |
| Fixed multisine | B | 4.8895e-5 | **2.60×** | 0.052367 | 197.49 |
| Optimized | B | 2.2704e-5 | 1.21× | 0.026196 | 268.92 |
| Passive | C | 5.7493e-6 | 1.00× | 0.005132 | 491.98 |
| Fixed multisine | C | 6.6275e-5 | **11.53×** | 0.031823 | 283.42 |
| Optimized | C | 4.4356e-5 | **7.71×** | 0.028855 | **162.15** |

The nominal optimizer is not robust across entities and fitted models; fixed multisine produces the consistent information gain. Local matrices are full rank in these finite-data diagnostics, but high condition numbers persist.

Conventional constrained one-step physical identification gives:

| Excitation | Normalized parameter RMSE | Mean parameters at boundaries | Mean Jacobian condition |
|---|---:|---:|---:|
| Passive | 4.026322 | 2.667 | 503.65 |
| Fixed multisine | **3.354670** | 2.667 | 420.61 |
| Optimized | 3.720307 | **2.000** | **360.84** |

Active excitation improves some estimation and conditioning metrics, but errors remain large. This is practical non-identifiability/estimation weakness, not a solved identification problem. Truth parameters were used only to calculate estimation error after fitting.

Across all fresh episodes, active/passive duration is identical and mean drive-energy ratio is **1.0**; maximum ratio error is below `3.4e-16`. Maximum absolute drive was `1.075127` passive, `1.015938` fixed, and `1.029644` optimized. These are matched simulated controls, not measured actuator energy or safe physical limits.

## 5. Fresh held-out diagnosis

Three-seed means; all rows use the same P8.2 noisy load/reference model except original NeuroCore. Original NeuroCore has observation-only information and is not an architecture-matched comparison. P8.2 D versus P8.3 profile under optimized excitation is the matched-information architecture comparison.

| Configuration | Novel FA | Primary missed | Bias missed | Drift missed | Gradual missed | Combined missed | Transition FA | Extended-normal FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original NeuroCore, observation only | **0.048148** | **0.580018** | 0.935673 | 0.890411 | **0.751244** | 0.900309 | **0.121820** | **0.113788** |
| P8.2 D passive | 0.092896 | 0.791188 | **0.406433** | **0.353070** | 0.790476 | **0.426190** | 0.190667 | 0.145367 |
| P8.3 profile passive | 0.116576 | 0.856322 | 0.400585 | 0.320175 | 0.796825 | 0.435714 | 0.161333 | 0.098814 |
| P8.3 fixed multisine | 0.111111 | 0.856322 | 0.415205 | 0.357456 | 0.844444 | 0.445238 | 0.193333 | 0.093983 |
| P8.2 D optimized | 0.092896 | 0.785441 | 0.406433 | 0.353070 | **0.773016** | **0.426190** | 0.190667 | 0.150637 |
| P8.3 profile optimized | 0.116576 | **0.716475** | 0.412281 | 0.357456 | 0.836508 | 0.435714 | 0.200000 | 0.178305 |

No row meets all targets. Optimized profiling improves primary sample misses relative to its passive control but does not improve novel false alarms and worsens transition/extended-normal false alarms. Under matched optimized information, P8.2 D has fewer false alarms but more primary misses; neither is acceptable. Information gains from fixed multisine do not translate into diagnostic gains.

For optimized profiling, primary **event miss is 0.111111**, while sample miss is **0.716475**. Mean latency among detected primary events is **3.222222 samples**; this is conditional on detected events and has survivorship bias. Passive/fixed event misses are `0.222222/0.333333`, with conditional latencies `23.5/27.166667` samples. Optimized gradual-event miss is zero but gradual sample miss is `0.836508`: eventual detection is not timely or complete detection. Optimized primary diagnostic coverage is `0.820444` and insufficient-excitation rate is `0.157333`. Full scenario/event metrics and per-seed dispersion are in the artifacts.

## 6. Minimum additional measurement

For the tested three causes—unknown fixed load, spring degradation, and primary sensor bias—the local enumeration gives:

| Configuration | Rank / 3 | Direct primary/reference consistency |
|---|---:|---|
| Primary only | 2 | No |
| Load only | 3 | No |
| Reference only | 2 | Yes |
| Load + independent position/velocity reference | **3** | **Yes** |

The minimum supported configuration for all three causes plus sensor consistency is **noisy load plus an independent two-channel position/velocity reference**, together with the existing primary sensors. Active command shaping needs no additional sensor. Load alone is sufficient only for the narrower local rank problem with a trusted primary sensor.

Current, voltage, torque, electrical power, vibration, and temperature are not ranked: the simulator contains no corresponding electrical, thermal, or vibration physics. A future low-cost prototype recommendation is therefore limited to the tested load/reference channels, not a validated hardware bill of materials.

## 7. Numerical and embedded analysis

Analytical storage, excluding common thresholds, identifiers, and input/delay buffers:

- Model, delay, dynamic scale, two sensor scales, and information threshold: **36 float32 bytes/entity**.
- Ten symmetric information entries, four right-hand-side entries, and two sensor EWMA values: **64 float32 bytes/session**.
- Per valid physical sample: approximately **55 scalar multiply/add equivalents**, two sensor EWMA MACs, and small fixed-size divisions. Complexity is bounded `O(p²+n³)` with `p=4,n=3`.
- Offline multisine search and SVD/pseudoinverse diagnostics are host/offline operations, not embedded inference.

The new profile has **no fixed-point implementation**. Schur cancellation and the observed ill-conditioning require range/precision analysis before MCU fixed-point use. The P8.2 single-source Q16-authoritative gate is preserved unchanged and applies only to the original predictor; its focused regression passed **4 passed, 1 xfailed**. No MCU/FPGA/neuromorphic timing, energy, firmware, or deployment advantage is claimed.

## 8. Limitations and next physical requirement

- All additional measurements are synthetic, noisy, delayed, and incomplete. No real-data or hardware experiment was performed.
- One-step equation-error fitting retains errors-in-variables and model mismatch. Informative input alone does not remove them.
- Nominal optimized excitation is not robust to entity variation and fitted-model error; robust or Bayesian design over parameter uncertainty is preferable to more point-optimal tuning.
- Safe online adaptation, physical interventions, causal validation, and field-fault validation remain unresolved.
- Event latency is reported only for detected events and must be read with sample/event misses.
- The strongest next requirement is a real, independently calibrated degradation-sensitive measurement and a model that represents its physics. More point optimization on the same residuals is not justified.

## 9. Verification and reproduction

Python: `C:/Users/My PC/OneDrive/Documents/Kimi/Workspaces/PulseTech/NeuroCore/.venv/Scripts/python.exe`, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1.

- PulseTech focused P8.2/P8.3 tests: **11 passed**.
- NeuroCore Q16 focused regression: **4 passed, 1 xfailed**.
- Ruff: passed for new modules and tests.

From `.worktrees/PulseTech-P8-3` with the existing environment:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="../NeuroCore-P8-3/src;src" python -m machinepulse.industrial.p8_3_diagnosis --seeds 1 --length 128 --output reports/p8_3/active_development.json
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="../NeuroCore-P8-3/src;src" python -m machinepulse.industrial.p8_3_diagnosis --seeds 9103,10103,11117 --length 128 --output reports/p8_3/active_holdout.json
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="../NeuroCore-P8-3/src;src" python -m machinepulse.industrial.experiment_p8 --seeds 9103,10103,11117 --length 128 --candidates p8_aux_conservative --expanded --skip-p7 --output reports/p8_3/neurocore_observation_holdout.json
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="../NeuroCore-P8-3/src;src" python -m pytest tests/test_p8_2.py tests/test_p8_3.py -q
python scripts/build_p8_3_summary.py
```

From `.worktrees/NeuroCore-P8-3`:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest tests/test_p8_reference.py -q
```

Machine-readable results: `reports/p8_3/active_development.json`, `active_holdout.json`, `neurocore_observation_holdout.json`, and `summary.json`.
