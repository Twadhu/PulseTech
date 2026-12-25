# P7–P8.3 scientific postmortem

## Scope and decision

This review covers the preserved P7, P8, P8.1, P8.2, and P8.3 records and the independently supplied anchored-diagnosis study. The independent implementation was reviewed and its focused reproduction verifier passed on Windows with zero numerical differences at tolerance `1e-6` for motor seed `30011` and oscillator seed `20011`, including published- and corrected-load oscillator variants.

The evidence supports **Partial advance**, not deployment or a claim of scientific novelty. All anchored-diagnosis results are simulation-only. Earlier real-bearing results remain limited to the passive CWRU/Paderborn protocols described in the P7 report; they are not validation of anchored diagnosis.

Primary records: [P7](../P7_FINAL_REPORT.md), [P8](../P8_FINAL_REPORT.md), [P8.1](../P8_1_REPORT.md), [P8.2](../P8_2_REPORT.md), [P8.3](../P8_3_REPORT.md), and the [independent study](../INDEPENDENT_ANCHORED_STUDY.md).

## What previous work established

The newer result does not erase these achievements:

- **P7:** predictive entity/context memory, multi-timescale state, delayed-action features, health-masked selective updates, and event-driven computation improved several adaptive prediction and retention metrics with fewer updates. Persistence still won important one-step metrics; detection calibration and false alarms remained weak. Direct real-data transfer was more useful than normal-only adaptation in parts of the passive bearing evaluation.
- **P8:** preserved adverse evidence and showed that prediction quality is not equivalent to reliable diagnosis.
- **P8.1:** identified residual absorption and context/fault confounding, and established a local ambiguous-decision numerical guard without claiming global equivalence.
- **P8.2:** established a single-source Q16-authoritative gate with zero decision disagreement on the tested traces, explicit diagnostic/abstention states, and bounded scalar resource estimates. Its additional load/reference channels were synthetic and did not solve overall detection.
- **P8.3:** showed that fixed multisine excitation can increase projected fault information by up to 11.53× in the tested cases, that a nominal optimized waveform need not generalize across entities, and that eventual event detection can coexist with high sample-level miss. It also retained the exact observation-only structural counterexamples.

These are useful mechanisms and negative results. The error is to interpret them as stronger diagnostic evidence than their protocols support.

## Defect and limitation classification

### 1. Implementation defects

#### Generator ignored context load

The P8.2/P8.3 generator forced load `2.25` regardless of the context label. This made commissioning labels, model residuals, and simulated physics inconsistent. The independent patch adds optional `honor_context`; its default `False` preserves published P8.2/P8.3 behavior, while `True` exposes the corrected experiment.

The defect is real, but it is not the main explanation for missed faults:

- Published-load mean parameter error: `2.914`.
- Corrected-load mean parameter error: `0.978`.
- P8.2-D primary sample miss: `0.828` with published loads versus `0.818` with corrected loads.

Trajectory commissioning error improved from `0.23` to `0.09`, and 2.5 of 3 delays were recovered. Thus context consistency materially improves physical estimation without by itself solving sample-level detection.

#### P11 physical-model defects

The supplied P11 checks were independently rerun on base `4ebdfa30569190d9158ffaff676ef02e1c322a65` and reproduced:

- Omitting `L di/dt` biased resistance estimates high by approximately `0.082 Ω`.
- `thermal_scale` multiplied heating and cooling together, leaving steady temperature essentially unchanged.
- `cooling_scale` incorrectly multiplied external mechanical load; at `0.5`, speed changed from `11.3433073303` to `14.2008815471` rad/s.
- Resistance did not depend on temperature and viscous friction power did not enter the thermal state.

These corrections belong to a separate P11 branch and are not silently included in anchored diagnosis.

### 2. Mathematical and estimation mistakes

#### One-step equation error discarded trajectory information

The one-step model explains the next observation using the previous observation. After a persistent change enters that previous observation, the innovation can return toward normal even though the physical fault remains. P8.1 identified the symptom; the independent trajectory analysis quantifies the information loss.

For known nuisance parameters, the stored oscillator example reports trajectory/one-step information gains of roughly 60–14,275, depending on entity and horizon. These are model-based Fisher-information comparisons, not guaranteed detector improvements.

#### Differenced noise is not independent

If position noise samples are independent with variance `σ²`, one-step differences have MA(1) covariance

```text
Σ = σ² tridiag(-1, 2, -1).
```

Treating differenced samples as independent misstates likelihood, information, and uncertainty. A correct implementation must either model this covariance or avoid creating the differenced-noise representation.

#### Abstraction rank was confused with actual-plant rank

The P8.2/P8.3 scalar fixed-context abstraction has exactly collinear load and fault columns, hence observation-only rank 2/3. That derivation remains valid for that abstraction.

It does not establish that the complete nonlinear oscillator trajectory generator has the same rank. Finite-trajectory sensitivities for load, fault, and position bias are rank 3/3 for all three entities, with scaled condition numbers `1.4218`, `1.5376`, and `2.8765`. Therefore P8.3's broad decision “additional physical information required” was **not justified for that specific oscillator benchmark**. Extra information can still help sensor consistency and other faults, but it was not mathematically necessary merely to make those three trajectory columns independent.

By contrast, the motor magnet-loss/encoder-scale ambiguity remains structural when neither torque/current information nor a second independent speed reference is available. Excitation cannot remove an exact structural nullspace; it can only improve nonzero, weak directions.

### 3. Experimental-design weaknesses

- **Boundary estimates and delay errors:** parameter bounds, inconsistent loads, one-step fitting, ill-conditioning, and delayed actions interacted. Boundary counts alone do not prove structural non-identifiability. Report load-consistent trajectory fits, delay residuals, parameter uncertainty, and conditioning together.
- **Too few fresh P8.3 seeds:** three fresh seeds provide useful adverse evidence but weak distributional resolution. The independent eight-seed oscillator protocol is a different experiment and must not replace or rewrite P8.3's historical numbers.
- **Threshold calibration near its operating point:** normal-calibration p95 leaves little false-alarm margin under distribution shift. Transition and extended-normal false alarms exposed this limitation. Tail calibration needs explicit confidence analysis and held-out legitimate variation, not repeated threshold tuning on spent seeds.
- **Confusing eventual event detection with timely detection:** P8.3 optimized profiling had primary event miss `0.111111` but primary sample miss `0.716475`; conditional latency excludes undetected events and has survivorship bias.
- **Non-matched comparisons:** observation-only NeuroCore and load/reference-informed configurations do not isolate architectural value. Equal-information controls, equal calibration budgets, and paired seeds are required.
- **Passive real-data limits:** CWRU/Paderborn do not validate controlled action effects, commissioned anchored references, or the new motor model. Paderborn's reused healthy bearing does not establish independent-bearing generalization.

### 4. Adaptive learning and fault absorption

With independent random-walk rates `qn` for nominal/nuisance adaptation and `qf` for an unmodelled persistent fault, the fraction absorbed into the nominal estimate is approximately

```text
qn / (qn + qf).
```

Only a truly fixed healthy anchor has zero theoretical absorption in this construction. Event gating and health masks reduce updates but do not establish that every accepted update is healthy. Learning authorization must depend on diagnostic state, uncertainty, excitation, and physical consistency; unresolved fault directions must remain frozen.

### 5. Valid negative results that remain

- Exact load/fault or magnet/encoder nullspaces cannot be repaired by more thresholds or excitation alone.
- Sensor bias can be indistinguishable from an input/equilibrium change without a trusted reference.
- Formal full rank does not guarantee reliable finite-noise estimation; excitation, conditioning, model mismatch, and uncertainty still matter.
- Additional noisy, delayed, missing channels can worsen detection even when they increase nominal rank.
- P7–P8.3 do not support industrial readiness, hardware efficiency, or safe control authorization.

## Preserve the actual P8.3 result

The historical fresh three-seed optimized-profile row remains:

| Metric | Value |
|---|---:|
| Novel false alarms | 0.116576 |
| Primary sample miss | 0.716475 |
| Transition false alarms | 0.200000 |
| Extended-normal false alarms | 0.178305 |

The independent anchored eight-seed row (`0.001 ± 0.002` novel FA and `0.218 ± 0.062` primary miss) uses another protocol and seed set. It is new comparative evidence, not a correction to those stored P8.3 values.

## Methodological changes for future research

1. **Test the simulated plant, not only its abstraction.** Compute trajectory Jacobians, scaled conditioning, and structural counterexamples on the exact generator.
2. **Separate implementation repair from mechanism evaluation.** Preserve default historical behavior, add an explicit corrected configuration, and report both.
3. **Use trajectory/output-error estimation alongside equation error.** Account for correlated noise and errors in variables.
4. **Freeze the full decision contract before holdout.** Include thresholds, commissioning, delays, missing-data handling, excitation, and resource limits.
5. **Report a metric hierarchy.** Keep exact isolation, correct ambiguity sets, wrong verdicts, abstentions, event detection, sample detection, and conditional latency distinct.
6. **Use paired, equal-information controls.** Include persistence, EWMA/RLS, direct transfer, and fixed excitation where relevant.
7. **Treat abstention and ambiguity as information states.** Do not force a unique label when posterior support is a set.
8. **Version healthy references and learning decisions.** Record why adaptation was allowed and provide rollback.
9. **Use fresh seeds after every tuning change.** Increase seed counts only after the cheap one-seed reproduction and analytical checks pass.
10. **Advance to a low-voltage bench motor.** Commission healthy references, apply reversible physical interventions, independently measure current/voltage/speed/temperature, and preregister detection and calibration criteria before field claims.

## Bottom line

The main advance is not “a better threshold.” It is a shift from absorbed one-step innovations to anchored trajectory inference, explicit posterior ambiguity, and physically meaningful information analysis. The main lesson is equally important: a mathematically correct rank argument about a reduced model cannot be transferred to a richer simulator without checking that simulator. Preserve the working predictive/numerical mechanisms, correct the defective experimental assumptions, and keep physical validation as the next milestone.
