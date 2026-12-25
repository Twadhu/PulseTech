# NeuroCore / MachinePulse P8.2 — Physical Observability and Reliable Diagnosis

## Decision: **Redesign**

Additional information resolves specific local non-identifiability, and redundant sensing improves sensor-fault detection. No A–D detector meets the overall P8 detection targets under noisy, delayed, incomplete measurements. A separate single-source Q16 gate eliminates cross-precision decision disagreement and passes all tested numerical traces.

Baselines were exactly NeuroCore `418c55f5e3ec30be8c3442164c803ce692b135d2` and PulseTech `9d6eb99d0ccf3415bdda81b845a0058192663304`. P11 commit `4ebdfa30569190d9158ffaff676ef02e1c322a65` was inspected read-only for normalized residuals, parameter rank/uncertainty, hypothesis ambiguity, and independent-load/reference requirements. P8.1, NeuroSafe, and Copilot industrial branches were not modified.

## 1. Mathematical formulation and counterexamples

The tested abstraction is

```
x(t+1) = f(x(t),u(t),θ,c(t),d(t)) + w(t)
y(t) = h(x(t)) + b(t) + v(t)
r = Jc Δc + Jd Δd + Jb Δb + ε
```

For the scalar residual `r_t=y_{t+1}-(1-k0)y_t-g*u_t`, with `k(c,d)=k0+kc(c-c0)+kd*d` and `y=x+b`, the local sensitivity row is

```
J_t = [x_t*kc, x_t*kd, k0].
```

The context and degradation columns are exactly collinear. Observation-only rank is therefore two for three causes, with null direction `(1,-kc/kd,0)=(1,-0.5,0)`. Projecting residuals onto `P⊥=I-Jc Jc†` leaves only `2.23e-16` of the degradation direction: context projection alone rejects the fault as well as the context.

An explicit bias counterexample uses `k0=0.2`, `g=0.8`, input `u=0.5`, and bias `b=0.1`. An alternative bias-free system with input `u'=0.525` and initial state shifted by `0.1` produces observations identical to the biased system to `1.11e-16`. A trusted reference or known input/equilibrium is required to separate them.

### Local information budgets

| Information | Numerical rank / 3 | Condition number |
|---|---:|---:|
| A: observations only | 2 | Rank deficient |
| B: add load measurement | 3 | 12.1055 |
| Reference only, without load | 2 | Rank deficient |
| C/D: load plus redundant sensor | 3 | **3.7655** |

These are noise-free local ranks, not detection guarantees. Finite-data physical parameter Jacobians were full rank four but ill-conditioned: condition numbers **208.26, 245.21, and 263.10** for the three entities. This explains why formal identifiability did not imply reliable noisy diagnosis.

## 2. Selected mechanism and matched controls

The experiment used the existing delayed nonlinear dynamics and added only synthetic measurement channels:

- Load: standard deviation `0.04`, one-sample delay, 6% missing.
- Two-channel reference: standard deviations `[0.012,0.025]`, one-sample delay, 8% missing per channel, unknown offset estimated from normal data.
- Primary measurements retained their original noise and health masks.

Simulator truth synthesized measurements but was not stored in `InformationEpisode` or exposed to fitting/scoring. Labels were used only for evaluation.

A is a conventional observation-only Euler residual control. B adds measured load and constrained four-parameter physical identification. C adds reference residuals using instantaneous evidence. D uses the **same information as C**, but computes physical residuals on the reference stream and fuses signed sequential physical/sensor evidence with a calibrated maximum score, not an independence assumption. D emits healthy, sensor, physical/context, combined, ambiguous, or insufficient-evidence states. Fault abstentions count as misses.

The original NeuroCore conservative monitor was also evaluated separately on the same fresh seeds. Differently informed rows are not evidence of architectural superiority; C versus D is the matched-information mechanism comparison.

## 3. Fresh information-value results

Seeds `6001,7007,8009`, length 128; configurations and thresholds were frozen after development seed 1. Values are three-seed means.

| Configuration | Novel FA | Primary missed | Bias missed | Drift missed | Gradual missed | Combined missed | Transition FA | Extended-normal FA | Primary fault abstention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original NeuroCore, no extra information | 0.137037 | 0.701149 | — | — | — | — | — | — | — |
| A: observations only | 0.072860 | 0.852490 | 0.903509 | 0.929825 | 0.904762 | 0.909524 | 0.060000 | 0.093544 | 0.224138 |
| B: + noisy load | 0.061931 | 0.902299 | 0.912281 | 0.938596 | 0.934921 | 0.909524 | 0.057333 | 0.068072 | 0.262452 |
| C: + load/reference | **0.036430** | 0.940613 | 0.394737 | 0.515351 | 0.952381 | 0.480952 | **0.041333** | **0.047431** | 0.159004 |
| D: hybrid, same information as C | **0.045537** | **0.666667** | **0.371345** | **0.410088** | **0.741270** | **0.454762** | 0.144000 | 0.152833 | 0.159004 |

No row meets missed deviations `<0.40`. D's mean novel false-alarm rate passes, but its transition and extended-normal rates fail. C improves bias detection but worsens physical-deviation misses. Load alone did not improve detection. Redundancy provides most of the sensor-fault information gain; the hybrid improves sensitivity but not robustness.

Primary diagnostic coverage was 0.771 for A, 0.724 for B, and 0.815 for C/D. Full per-scenario coverage, abstention, dispersion, and diagnosis counts are in the machine-readable artifacts.

## 4. Numerical stability: single-source integer authority

P8.1 shifts alarm/event boundaries by `m` and abstains around the shifted boundaries. Thus margins are not nested abstentions: they alter update timing and learning trajectories. Independent pipelines can also disagree at a newly shifted boundary.

P8.2 instead executes Q16 first and supplies its alarm, authorization, and update decisions to the floating reference. Decision agreement is exact by construction; only arithmetic is replicated. The preserved P8.1 margin `m=0.01` remains inside the Q16 gate. This is a synchronization contract, not a global stability proof.

| Trace / mechanism | Updates | Maximum prediction error | Decision disagreement |
|---|---:|---:|---:|
| P8.1 independent, `m=0.10` | 168 | 0.0576169474 | First update mismatch at 886 |
| P8.2 single-source, `m=0.10` | 168 | **0.0002042708** | **0** |
| P8.2 single-source, original trace, `m=0.01` | 220 | **0.0001729218** | **0** |
| Fresh 491/497, `m=0.01` | 258 | **0.0002992094** | **0** |
| Fresh 592/599, `m=0.01` | 312 | **0.0002839720** | **0** |
| Fresh 693/701, `m=0.01` | 256 | **0.0002140844** | **0** |

The controlled `m=0.10` ablation isolates decision desynchronization as the earlier failure cause; reduced updates and arithmetic alone did not reproduce it. All rows used 2,000 steps with zero saturation and zero int64 overflow. The original unguarded strict xfail remains unchanged.

## 5. Embedded cost estimates

Analytical model/evidence storage, excluding common thresholds and session bookkeeping:

| Configuration | Persistent bytes/entity | Sequential state | Approximate online work |
|---|---:|---:|---|
| A | 40 B | 0 | 8 linear MACs |
| B | 28 B | 0 | 12 multiply-add equivalents + 2 divisions |
| C | 44 B | 0 | B + 2 sensor subtractions |
| D | 44 B | 16 B | C + 4 EWMA MACs |

These are float32 array estimates, not measured allocations. The integer-authoritative gate adds no embedded gate state; floating replication is host validation only. Operations are scalar, bounded, and suitable for MCU/ FPGA implementation, but no timing, energy, firmware, FPGA, or neuromorphic advantage is claimed.

## 6. Remaining limitations

- Additional load/reference channels exist only in this synthetic protocol. CWRU and Paderborn do not contain the required independent measurements, so no real-data experiment was performed or fabricated.
- Physical prediction, H8, adaptation frequency, unseen RMSE, retention RMSE, and interval targets are not claimed for the detection-only A–D mechanism. The original NeuroCore control artifact retains its full metrics.
- Normal-prefix fitting was evaluated; safe online selective adaptation under degradation remains unresolved.
- Sensor evidence is not a calibrated probability. Diagnosis counts are descriptive and include explicit insufficient/ambiguous states.
- Formal rank does not overcome weak fault excitation or ill-conditioning. Further progress requires a degradation-sensitive independent channel or informative excitation that increases the fault-direction norm, not more thresholds on the same residuals.
- The integer gate has no C/firmware integration here and no global stability guarantee.

## 7. Verification and reproduction

- NeuroCore: **72 passed, 1 xfailed**.
- PulseTech focused tests: **4 passed**.
- Ruff: passed in both repositories.

From `PulseTech-P8-2`:

```bash
python -m machinepulse.industrial.p8_2_observability
python -m machinepulse.industrial.p8_2_information --seeds 1 --length 128
python -m machinepulse.industrial.p8_2_information --seeds 6001,7007,8009 --length 128 --output reports/p8_2/information_holdout.json
python -m machinepulse.industrial.experiment_p8 --seeds 6001,7007,8009 --length 128 --candidates p8_aux_conservative --expanded --skip-p7 --output reports/p8_2/neurocore_observation_holdout.json
python -m pytest tests/test_p8_2.py -q
python scripts/build_p8_2_summary.py
```

From `NeuroCore-P8-2`:

```bash
python experiments/p8_2_integer_gate.py
python experiments/p8_2_integer_gate.py --model-seed 491 --observation-seed 497 --output reports/p8_2/integer_gate_holdout_491.json
python experiments/p8_2_integer_gate.py --margin 0.10 --output reports/p8_2/integer_gate_margin_0_10_diagnostic.json
python -m pytest -q
```
