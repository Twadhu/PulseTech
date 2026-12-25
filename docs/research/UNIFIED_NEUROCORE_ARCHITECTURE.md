# Unified NeuroCore architecture and embedded pathway

## Status

This is a mathematical design, not a replacement implementation. The preserved anchored-diagnosis code remains the reference implementation; its successful assumptions and thresholds were not changed to force integration. No new compact proof-of-concept is claimed. The required next evidence is specified before implementation.

## Objective

Combine P7–P8.3's predictive, event-driven, multi-timescale, entity-specific, and hardware-oriented mechanisms with anchored trajectory inference, explicit ambiguity, physical identifiability, and electro-thermal-mechanical reasoning.

The central safety/scientific requirement is:

> Legitimate operating variation may update a reversible healthy memory, but unresolved physical degradation must not update the healthy reference, and neither diagnosis nor learning may implicitly authorize control.

## 1. Separate state and authority

Maintain the following as distinct, inspectable objects:

| Object | Meaning | Update authority |
|---|---|---|
| `x_t` | Fast physical state and trajectory | Measurement/prediction update each valid observation |
| `c_t` | Operating context: load, speed regime, environment, command | Measured or estimated with uncertainty |
| `A_v` | Immutable commissioned healthy anchor, version `v` | Verified maintenance/recommissioning only |
| `M_v` | Reversible adaptive healthy memory within declared tolerances | Gated learning only |
| `F_t` | Physical-fault posterior, including fault sets | Diagnostic inference only |
| `S_t` | Sensor-fault posterior and channel health | Diagnostic inference only |
| `U_t` | Parameter/state uncertainty and information sufficiency | Inference and excitation accounting |
| `L_t` | Learning authorization | Independent policy gate; never an actuator command |
| `D_t` | Diagnostic decision: healthy, fault set, ambiguous, insufficient | Diagnostic policy only |
| `C_t` | Future compensation/control authorization | Separate safety system; out of scope here |

A useful trajectory model is

```text
x_{t+1} = f(x_t, u_t, c_t; θA + δm + δf) + w_t
y_t     = h(x_t; θA + δm + δf) + H b_t + v_t.
```

`θA` is the versioned anchor, `δm` is tolerated legitimate variation, `δf` is physical degradation, and `b` is sensor degradation. Fast predictive state may use the P7 mechanism, but it must not overwrite `θA`.

## 2. Dual healthy memory

### Immutable anchor

Commissioning estimates `θA` and its covariance from verified healthy trajectories. Store the commissioning data hash, sensor calibration versions, operating envelope, model version, timestamp, and approval provenance. The anchored filter uses this fixed distribution, so persistent faults cannot be redefined as healthy by ordinary online updates.

Anchor replacement requires a maintenance/recommissioning event with independent evidence. Keep prior versions and rollback. Never update it solely because an online detector says “healthy.”

### Reversible adaptive memory

`M_v` tracks verified nuisance variation around `A_v`, subject to the commissioned engineering tolerance region. It may use P7's entity/context adapters and multiple timescales. Every update carries a reason, data window, information measure, and inverse/checkpoint so it can be rolled back.

Diagnosis should be computable against both `A_v` and the accepted `M_v`. Disagreement is evidence for review, not automatic permission to keep adapting.

## 3. Posterior faults and explicit ambiguity

For a Gaussian fault posterior `N(μ,P)`, the optimal free-fault-subset residual projection is obtained by deleting that subset's rows/columns from `(μ,P)`. This supplies subset-marginal fault isolation without treating every subset as uniquely identified.

Decisions should retain:

- exact singleton or unique physical verdict when supported;
- a correct ambiguity set when multiple causes remain observationally equivalent;
- insufficient information when excitation or measurements cannot support the decision;
- sensor/physical/combined states without hiding uncertainty;
- no forced unique diagnosis when the posterior mass is spread across a set.

The healthy tolerance region can be a composite box in physically meaningful coordinates. Coordinate-descent QP updates remain feasible when stopped early; early stopping is conservative for feasibility, not proof of global optimality.

## 4. Information-aware learning gate

Let `J_f` contain whitened trajectory sensitivities for unresolved fault directions and `J_m` those for permitted nuisance directions. A proposed update must fail closed for learning when any of these holds:

- active or unresolved physical/sensor alarm;
- inadequate trajectory information or excessive covariance;
- missing/invalid commissioning reference or context;
- poor sensor health, timestamp inconsistency, or excessive model mismatch;
- update would leave the commissioned tolerance region;
- posterior fault set contains the proposed adaptation direction;
- maintenance/state version is inconsistent.

A constrained projected update is one candidate:

```text
P⊥ = I - Jf (Jfᵀ W Jf + λI)⁻¹ Jfᵀ W
δm ← ΠB [δm + η P⊥ g].
```

`ΠB` projects onto the approved healthy box and `g` is the nominal-learning gradient/normal-equation step. This blocks only the identified local fault subspace. If `Jf` is unknown, ill-conditioned, or too broad, adaptation must stop rather than inventing an orthogonal direction.

Learning authorization is independent of diagnosis and future control. `D_t=healthy` is not sufficient for `L_t=allow`, and `L_t=allow` never implies `C_t=allow`.

## 5. Multi-timescale and event-driven integration

- **Fast path:** bounded physical state prediction, channel health, timestamp/dropout handling, and residual generation.
- **Window path:** anchored trajectory filtering, covariance checks, information sufficiency, and diagnostic decision.
- **Alarm path:** event-triggered fault-subset isolation and more expensive consistency checks.
- **Slow path:** reversible nuisance adaptation, retention checks, calibration monitoring, and memory versioning.
- **Maintenance path:** verified anchor recommissioning only.

P7's event gate can reduce computation and updates, but it is not evidence that an update is healthy. P8.2's Q16 gate remains a separate numerical reference for its original predictor, not a fixed-point proof for this new filter.

## 6. Physical consistency and information requirements

Before claiming identifiability, compute sensitivities on the actual plant and trajectory, not only a reduced one-step abstraction. Report scaled rank, conditioning, posterior uncertainty, and structural counterexamples. Account for MA(1) noise when differencing independent position measurements.

For the motor:

- magnet loss and encoder scale can remain exactly ambiguous without torque/current information or a second speed reference;
- cooling loss needs long thermal horizons and has much weaker/tardier evidence than fast electrical faults;
- temperature-dependent resistance couples electrical and thermal states;
- viscous friction heat is `bω²` in watts, multiplied by an explicit thermal efficiency;
- active excitation cannot remove an exact nullspace and requires separate safety authorization in any physical experiment.

## 7. Embedded analytical budget

The supplied motor filter reports **77 persistent float32 values ≈ 308 bytes**, excluding parameters, calibration, identifiers, and runtime buffers.

Approximate operation counts from the independent study:

| Path | Work |
|---|---:|
| 1-second filter window | 700–900 MACs |
| Decision | Up to about 2,500 MACs |
| Alarm with 28 subsets | 30,000–60,000 MACs |

Scalar covariance updates are `O(n²)` with `n=11/12`. There is no matrix inverse per measurement; one `7×7` inverse is used per decision. These are analytical counts, not target-device timing, RAM/flash, energy, or worst-case scheduling measurements.

## 8. Numerical and implementation pathway

The stored-value experiments support further investigation, not a fixed-point claim:

| Storage | Alarm disagreement | Maximum fault error/design | Interpretation |
|---|---:|---:|---|
| Float32 | 0 | `2.54e-5` | Reference candidate |
| Q31 | 0 | `1.76e-5` | Promising storage rounding |
| Q23 | `9.66e-5` | `0.00607` | Marginal; requires analysis |
| Q15 | `0.41054` | `20.85` | Rejected; covariance became indefinite |

Recommended sequence:

1. Implement a portable **float32 C reference** and compare traces against the preserved Python reference.
2. Check symmetry, positive semidefiniteness, finite values, condition proxies, and Cholesky/LDL failure at every relevant update.
3. Define physical-unit scaling, covariance scaling, widened accumulators, rounding, explicit saturation, and overflow telemetry before choosing integer formats.
4. Isolate event-triggered subset enumeration and measure its worst-case alarm-burst budget, including repeated alarms and backlog policy.
5. Add deterministic replay, adversarial covariance tests, and cross-precision decision comparisons. Preserve P8.2 Q16 results as a separate regression reference.
6. Only then measure MCU cycles, stack, static memory, flash, latency, and energy. Evaluate FPGA/neuromorphic mappings only where their arithmetic and event model fit the actual algorithm.

No complete integer-arithmetic filter, firmware platform, FPGA design, or neuromorphic advantage is claimed here.

## 9. Evidence required before integration code

A cheap proof-of-concept is justified only after these contracts are executable:

- versioned anchor/adaptive-memory schema and rollback test;
- fault-direction projection with an exact ambiguity test and an insufficient-information test;
- learning-gate test proving that unresolved faults cannot update either healthy memory;
- trajectory replay comparing anchored and adaptive references under legitimate load change and persistent degradation;
- resource trace including alarm bursts and numerical failure injection;
- preregistered equal-information controls and fresh seeds after all design choices freeze.

The decisive external milestone remains a low-voltage bench motor with calibrated current, voltage, speed, and temperature measurements; reversible load, cooling, friction, magnet/encoder, and sensor interventions; commissioned healthy references; and untouched held-out trials.
