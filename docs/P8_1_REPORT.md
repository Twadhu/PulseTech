# NeuroCore / MachinePulse P8.1 — Targeted Recovery

## Decision: **Redesign**

The observation-only detector remains unsolved. A compact analytical-redundancy probe improved sensitivity but produced unacceptable false alarms under unfamiliar healthy operation. A separate opt-in numerical guard is promising and passed fresh numerical holdouts, but it does not resolve detection and is not a worst-case equivalence proof.

Baselines were exactly NeuroCore `8fb89f75bd8cb51ee0c2e3b95b215cb2b475d309` and PulseTech `a5f015e0bc34914a2761243abafd6de9ba3486c1`. P8, NeuroSafe, and Copilot industrial branches were not modified.

## Mathematical findings

### 1. Persistent offset is not persistent innovation

The conservative auxiliary predictor is dominated by previous observations. After an offset enters that state, its one-step residual returns toward normal. Slow residual accumulation therefore cannot recover information that the representation has already absorbed.

Raw observation-level evidence was also insufficient: healthy context changes produced overlapping level statistics. The first probe was rejected without threshold retuning.

### 2. Context and degradation are confounded

The second probe fitted the semi-parametric Euler consistency model

```
Δv_t = βᵀφ(x_{t-1}, v_{t-1}, a_{t-1}, a_{t-2}) + ε_t
r_v,t = Δv_t - βᵀφ_t
r_x,t = x_t - x_{t-1} - Δt v_t
E_t = (1-α)E_{t-1} + α S^{-1}[r_v,t, r_x,t]ᵀ
```

with eight normal-fitted coefficients and the score `sqrt(mean(E_t²))`. It used only observations, delayed actions, health masks, and declared-normal fitting prefixes. Channel 0 was explicitly treated as position and channel 1 as velocity; this is a physics-informed setting, not a general observation-only solution.

A persistent residual can be explained either by physical degradation or by an unfamiliar healthy coefficient/load regime. The observations and actions tested here do not identify which occurred. The minimum useful additional information is an independent operating-context/load observation; persistent sensor offset additionally requires an independent redundant measurement or trusted reference. Hidden simulator states and labels were not used.

## Compact before/after experiment

Development seed 1, length 128. Values are rounded; these are not independent held-out results. The physics row uses the frozen probe `α=0.05`, matched normal recalibration, and no test-label fitting.

| Metric | P8 conservative, same seed | Euler consistency probe |
|---|---:|---:|
| Primary false alarms | 0.005556 | **0.293 — fail** |
| Primary missed deviations | 0.816092 | **0.468 — fail** |
| Sensor-bias misses | 0.912281 | 0.224 |
| Sensor-drift misses | 0.993151 | 0.214 |
| Gradual-deviation misses | 0.796020 | 0.316 |
| Combined-disturbance misses | 0.902985 | 0.640 |
| Legitimate-transition false alarms | 0.093496 | **0.308 — fail** |
| Extended-normal false alarms | 0.123159 | **0.544 — fail** |

The sensitivity gain is real but inseparable from healthy-context mismatch at the required false-alarm rate. No full candidate integration, fresh synthetic selection run, CWRU, or Paderborn evaluation was justified. Prediction, coverage, adaptation, and resource targets are therefore not claimed for this detection-only probe.

## Quantization-aware ambiguous-decision guard

Let alarm evidence be `e`, event surprise be `s`, and choose normalized margin `m`. The opt-in guard uses shifted boundaries

```
b_alarm = threshold + m
b_event = 1 + m
```

and declares ambiguity when `|e-b_alarm| ≤ m` or, after warm-up updates, `|s-b_event| ≤ m`. Learning requires a declared-normal request, a healthy observation, no alarm, and no ambiguity. With `m=0`, original P8 behavior is retained and the original strict xfail is unchanged.

For a perturbation smaller than the distance to the applicable boundary, that boundary decision cannot change. Samples inside the explicit ambiguous region abstain from learning. This is a local stability condition, not proof that independently executing float and Q16 pipelines always make identical decisions.

The configuration was frozen at `m=0.01` before fresh-seed validation; no later tuning was performed.

| Numerical trace | Maximum prediction error | First update mismatch | Result |
|---|---:|---:|---|
| Original adverse trace, unguarded | 0.0666760785 | 1705 | Fail, preserved |
| Original adverse trace, `m=0.01` | 0.0001729218 | None | Pass |
| Fresh model/observation seeds 181/183 | 0.0003022686 | None | Pass |
| Fresh seeds 281/283 | 0.0002993716 | None | Pass |
| Fresh seeds 381/383 | 0.0002184956 | None | Pass |
| Original trace, adverse alternative `m=0.10` | 0.0576169474 | 886 | Fail, retained |

All guarded rows used 2,000 steps and had zero saturation and zero int64 overflow. The frozen guard had 41 ambiguous observations on the original trace and 38, 34, and 41 on the respective fresh traces. The larger-margin failure demonstrates that increasing the guard is not monotonically safe.

## Verification and limitations

- NeuroCore full regression: **71 passed, 1 xfailed**.
- Focused numerical regression: **3 passed, 1 xfailed**.
- Ruff passed for all changed Python files in both repositories.
- The implementation is limited to scalar Python float/Q16 references. No C reference, firmware, FPGA, hardware timing, energy, or physical-safety claim is added.
- The numerical guard is not yet integrated into the higher-level monitor or portable C implementation.
- Detector evidence comes from one development seed and is deliberately reported as adverse evidence, not generalized performance.
- No scientific novelty, deployment readiness, independent-bearing validation, or real-data improvement is claimed.

## Reproduction

From `PulseTech-P8-1`:

```bash
python -m machinepulse.industrial.experiment_p8 --seeds 1 --length 128 --candidates p8_aux_conservative --expanded --skip-p7 --output reports/p8_1/baseline_seed1.json
python scripts/probe_p8_1.py --seeds 1 --length 128
python scripts/probe_p8_1_physics.py --seeds 1 --length 128
```

From `NeuroCore-P8-1`:

```bash
python experiments/p8_1_robust_gate.py
python experiments/p8_1_robust_gate.py --margins 0.01 --model-seed 181 --observation-seed 183 --output reports/p8_1/holdout_181.json
python -m pytest tests/test_p8_reference.py -q
python -m pytest -q
```
