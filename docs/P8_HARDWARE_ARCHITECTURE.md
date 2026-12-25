# P8 hardware-oriented reference architecture and resource report

## Scope and evidence boundary

This report specifies a portable implementation of the immutable P7 predictor plus the P8 conservative auxiliary monitor. The conservative monitor is the numerical reference choice because it had the strongest development false-alarm/coverage trade-off; this choice is **not** an advance decision. Final synthetic eligibility is decided separately against the frozen acceptance contract.

Evidence is divided into four non-interchangeable levels:

| Level | What was actually done | What it does not establish |
|---|---|---|
| Python reference | Scalar float64/float32 and saturating Q16.16 models executed on deterministic probes | Target timing, energy, or physical safety |
| Host-compiled C99 | MSVC 14.41 build executed on the Windows host; float64 and Q16 outputs compared with Python | MCU/FPGA timing, cross-target numerical behavior, or energy |
| Cross-compiled firmware | **Not performed**: no gcc, clang, or ARM cross-compiler was available | Firmware compatibility or resource use on a target |
| Physical hardware | **Not performed** | Latency, throughput, power, energy, sensor performance, or control safety |

Energy remains `not_measured`. No result in this report supports deployment or medical/physical safety claims.

## Computational graph

![P8 computational graph](../reports/p8/figures/p8_architecture.png)

The chronological order is part of the contract:

1. Consume timestamped observation `y[t]`, current health `h[t]`, and the previously stored action taps. The current action is appended only after prediction.
2. On the first sample, initialize fast/medium/slow state and monitor persistence from the observation, emit persistence, abstain, and prohibit learning.
3. Form the 15-feature vector `[1, fast(2), medium(2), slow(2), tanh(fast)(2), actions(3×2)]`.
4. Compute the two-channel physical prediction from the shared readout plus entity/context adapter.
5. Compute physical residual, dropout-grown residual variance, and P7 surprise. These values remain distinct from P8 auxiliary evidence.
6. Compute detection-only auxiliary prediction `a[t] = 0.25 physical[t] + 0.75 persistence[t-1]`.
7. Compute healthy-channel auxiliary residuals, normal-calibrated scale, dropout-grown interval widths, and instantaneous RMS evidence.
8. Emit physical prediction, auxiliary prediction, intervals, evidence, threshold, alarm, and abstention before any authorized learning changes the state.
9. Learning requires an external declared-normal request, initialized state, at least one healthy channel, and no alarm. The benchmark's fault label is only a defensive barrier and is never a monitor feature or threshold input.
10. If authorized, update residual variance; if the P7 event gate also fires, apply health-masked NLMS, adapter-only leakage, and norm clamping. The shared readout is not adapted online.
11. Fill missing temporal-state inputs from predictions, update fast/medium/slow state and monitor persistence, then append the current action.

Multi-step rollout restores the episode-start snapshot, replays observations only through the declared rollout index with the same learning authorization, and then recursively consumes physical predictions only. Auxiliary predictions are never substituted into physical rollout metrics.

## Component implementation matrix

MAC counts below are exact for the fixed two-channel/two-action reference unless explicitly described as approximate auxiliary arithmetic. “Prediction MACs” excludes triggered learning, one-off calibration, object overhead, serialization, and host runtime overhead.

| Component | Arithmetic and nonlinear operations | Persistent/transient state | Declared range and precision | Dependencies and ordering | Parallelism | MCU / FPGA / mixed-signal suitability |
|---|---|---|---|---|---|---|
| Input validation and health mask | Shape/finiteness checks; compare health to zero; multiply residuals/fills by health | Observation, health, missing flags supplied by caller | Health `[0,1]`; numerical probe observations `[-3,3]` | Before residual evidence or learning | Channels independent | Trivial on MCU; lane-parallel on FPGA; keep digital because health semantics are discrete |
| Delayed action history | Shift two action vectors and append current action after prediction | `3×2` action values | Probe actions `[-1,1]` | Previous taps used at time `t`; current action affects `t+1` | Channel-wise | Small MCU register file or FPGA shift registers; no analog advantage identified |
| Fast/medium/slow state | Per channel: three pairs of multiplies and adds with coefficients `0.35/0.65`, `0.08/0.92`, `0.01/0.99` | Three two-channel vectors | Same normalized observation envelope; stable convex updates for finite inputs | Updated only after prediction/update decisions | Six independent filter lanes | Efficient scalar MCU; fully parallel FPGA; analog state would add leakage/retention calibration problems |
| Nonlinear features | Two `tanh(fast)` evaluations | No additional persistent state | `tanh` bounded `[-1,1]` | Before readout MACs | Two independent evaluations | libm in current host reference; MCU needs a bounded approximation; FPGA LUT/piecewise polynomial is a later verification item |
| Shared plus adapter readout | `15×2 = 30` prediction MACs | Shared weights `15×2`, combined adapter/effective weights `15×2` | Float64 reference; float32 state; Q16.16 storage with signed 64-bit accumulation | Features and learned weights must correspond to same entity/context | Two output dot products and 15 terms are parallelizable | Good MCU candidate at this size; FPGA can unroll channels/features; analog MACs are unjustified before device variability and precision studies |
| Physical residual and P7 surprise | Two subtractions, health multiplies, variance dropout scaling/floor, divisions by square root, mean square and square root | Per-adapter residual variance (2) | Variance floor `1e-4`; dropout growth `1 + 0.25×streak` | Physical prediction precedes surprise; no use of auxiliary evidence as a substitute | Channel-wise divisions/squares | MCU feasible but division/sqrt dominate naive cost; FPGA pipelining possible; no measured operation latency |
| Auxiliary prediction | Convex blend: four multiplies/adds, reported as **4 prediction MACs** | Monitor previous two-channel vector | `physical_weight=0.25`; persistence health-filled after scoring | Uses pre-update physical prediction and previous monitor state | Two independent channels | Very small digital cost; persistence is not a health diagnosis |
| Auxiliary residual and scale | Subtract, health multiply, divide by normal-only calibrated RMS scale; scale floor `1e-6` in Python monitor | Global scale (2); optional entity scales for other candidates | Calibration residuals are finite; missing channels excluded | Calibration uses declared-normal source records only; online scale is static for conservative reference | Channel-wise | MCU/FPGA straightforward; reciprocal can be precomputed only after equivalence testing |
| Dropout uncertainty | Increment/reset integer streak; scale by `1 + 0.25×current_dropout` | Two int64 streaks in portable state | Streak unbounded logically; target implementation needs an explicit saturation policy before deployment | Current dropout affects both physical variance and auxiliary interval | Channel-wise | Digital counters only; extended-missing behavior must be tested on target |
| P8 instantaneous evidence | Healthy-channel standardized square, mean, square root | No sequential evidence state for conservative reference | Evidence nonnegative; threshold fitted as normal-calibration p95 | Computed pre-update; warm-up/all-missing abstains | Channels reduce in parallel | Small MCU cost; FPGA tree reduction possible; no need for spiking representation |
| Interval output | `1.96 × scale × dropout_growth` for conservative static monitor | Two quantiles in generic monitor; portable output uses scale/threshold directly | Target empirical interval 95%; not a distribution-free guarantee | Applies to auxiliary, not physical, prediction | Channel-wise | Cheap digital scaling; calibration data governance is harder than arithmetic |
| Alarm and abstention | Evidence/threshold comparison; warm-up and health logic | Threshold scalar | Alarm is advisory deviation evidence only | Must precede learning authorization | Scalar | Digital; no actuation authority |
| Learning authorization | Boolean external request AND initialized AND healthy AND NOT alarm | External declaration plus monitor state | No fault label enters production monitor | Authorization computed before weight/variance changes | Scalar | Digital interlock; software authorization is not a physical safety interlock |
| Residual-variance adaptation | Authorized EWMA with rate `0.03×health`, residual square and `1e-4` floor | Two variance values | Finite normalized envelope only tested | Authorized samples only | Channel-wise | MCU friendly; adaptation can destroy surprise, so fault sequences must remain excluded |
| Event-gated NLMS | Denominator `1e-4 + Σfeature²`; triggered update reported as **30 update MACs**, plus leakage, division and norm operations | Effective adapter weights, shared weights, update counter | Adapter leakage `1e-5`; learning gain `0.2`; norm cap `25` | Only authorized and `surprise>1` or first eight updates | Feature/channel update lanes parallelizable | Sparse updates favor MCU energy research, but no energy was measured; FPGA can exploit triggered parallelism |
| Adapter norm clamp | Sum of 15 squares per channel, sqrt, divide, add shared weight | No extra persistent array beyond effective/shared weights | Clamp activates when norm exceeds `25` | P8 applies leakage/clamping to adapter contribution exactly as the portable P7 contract specifies | Channels independent | Needs careful fixed-point verification; analog implementation not justified |
| Checkpoint and diagnostics | Deterministic serialization, schema/version/configuration checks | All learned and session state, not just predictor weights | JSON host contract; embedded binary format not yet specified | Restore physical and monitor state atomically before resuming | Mostly sequential I/O | MCU storage/integrity/wear engineering remains future work |

## Exact resource accounting

The immutable P7 reference reported 2,816 persistent and 3,248 transient numerical array bytes and 30 prediction MACs. P8 adds monitor arrays and four auxiliary-blend MACs. For the conservative reference **before expanded stress sessions** are opened:

| Resource | P7 physical | P8 monitor | Combined |
|---|---:|---:|---:|
| Persistent numerical array payload | 2,816 B | 32 B | **2,848 B** |
| Transient numerical array payload | 4,176 B | 320 B | **4,496 B** |
| Combined array payload | — | — | **7,344 B** |
| Prediction MACs | 30 | 4 | **34** |
| Triggered update MACs | 30 | 0 | **30 when triggered** |

This passes the preferred budgets of 16 KiB combined live array payload and 90 prediction MACs. After the expanded scenarios open additional sessions, the generic Python monitor retains per-session arrays; the tradeoff reference grew to 11,328 B. A production implementation must define session eviction/pooling rather than assuming unlimited sessions. Entity-conditioned candidates also add scale arrays per entity.

These figures count numerical array payloads only. They exclude Python objects, dictionary keys, strings, allocator metadata, code, stack, JSON, communication buffers, sensor drivers, and operating-system overhead. They are not a complete firmware RAM/Flash measurement.

The MSVC host reports `sizeof(P8State)=680 B` and `sizeof(P8Q16State)=368 B` for the single fixed-configuration portable C state. These host struct sizes include alignment and are not interchangeable with the full Python model's multi-entity/multi-session array accounting.

## Numerical formats and verified behavior

### Float64 and float32

- Scalar float64 deliberately matches C operation order. Over the declared 2,000-step trained conservative probe, host C versus scalar Python maximum absolute prediction, auxiliary, and evidence errors were all **0.0**, exceeding the `1e-12` contract.
- Float32 maximum absolute physical-prediction error versus float64 was **1.4088385871802167e-7** over that probe.
- No claim is made that every compiler, fast-math setting, libm, or target produces bit-identical floating-point results.

### Q16.16

- Signed 32-bit storage represents approximately `[-32768, 32767.99998474121]` with resolution `2^-16 = 0.0000152587890625`.
- Dot products and multiplications use signed 64-bit intermediates. Stored values saturate to int32; saturation and signed 64-bit overflow are counted.
- Rounding is to nearest with ties away from zero. Division uses rounded absolute quotient/remainder logic with sign restoration.
- Current Q16 `tanh`, square root, and evidence calculations still use host floating-point/libm helpers around quantized state. This is a numerical reference, **not** a claim of a libm-free, integer-only firmware implementation.
- On the trained conservative 2,000-step probe (`observations [-3,3]`, actions `[-1,1]`, deterministic dropout bursts, declared-normal learning with monitor/event authorization), maximum Q16 prediction error versus float64 was **0.0001378840495648223**; short-256 maximum was **0.00006537583897786581**. Both pass the `0.005` target.
- The same trained probe reported zero saturations, zero int64 overflows, and zero update-decision mismatches.
- Host C Q16 versus Python Q16 prediction, auxiliary, and evidence maximum errors were **0.0** on the declared probe.

A separate random-model 2,000-step adaptive stress is a strict expected failure: event-gate divergence begins at step 1,705 and maximum Q16 prediction error reaches approximately **0.066676**. Therefore long-run Q16 stability is not established for arbitrary models or input streams. Future work must investigate decision-margin quantization, wider accumulators/state where needed, approximation error, and input/domain envelopes without hiding this failed probe.

## Conventional embedded implementation comparison

### MCU

The fixed two-channel workload is small enough to justify an MCU-first experiment: 34 prediction MACs, a small readout, and sparse 30-MAC updates. Division, square root, `tanh`, checkpoints, and calibration data handling require more attention than the MAC count. A first target build should use float32 and Q16 variants behind the same trace tests, with timing measured cycle-by-cycle on device. No MCU model, clock rate, or latency is asserted here.

### FPGA

FPGA parallelism is plausible across two output channels, feature MACs, temporal filters, and residual lanes. The workload is tiny, so a large parallel array is not justified by throughput evidence. A useful FPGA experiment would compare a sequential MAC engine with limited channel unrolling, measure LUT/DSP/BRAM usage and latency, and preserve exact Q16 rounding/saturation. Sequential candidates would require additional per-session state and reduction scheduling.

### Mixed-signal and neuromorphic pathways

| Pathway | Plausible gain | Certain cost/risk | P8 decision |
|---|---|---|---|
| Event-driven digital scheduling | Avoid work when no prediction/update is needed; exploit sparse NLMS | Interface and worst-case latency remain; monitor still evaluates incoming observations | Promising isolated scheduling experiment; not an accuracy improvement claim |
| Local digital plasticity | Keep adapter updates near weight memory | Additional control/state; authorization and contamination remain algorithmic problems | Relevant to a later memory-macro research prototype |
| Spiking state/readout | Event routing and local-neuron research compatibility | Conversion error, time-to-code latency, more state/operations, difficult calibration and checkpoint semantics | Not integrated; existing P7 compact LIF reservoir was worse and costlier |
| Analog integration/MACs | Potential dense low-power computation in a future device | Device mismatch, noise, drift, limited precision, ADC/DAC overhead, retraining/calibration, hard exact equivalence | Defer until digital baseline and device-level hypotheses are measured |
| Mixed-signal temporal state | Physical integration/leakage could embody timescales | Time-constant variation, retention limits, health/missing semantics and checkpointing become difficult | Exploratory only after MCU/sensor ground truth exists |
| Sparse FPGA scheduling | Match parallelism to event activity | Control overhead can exceed savings at this small workload | Compare against sequential MCU/FPGA baselines with measured utilization |

Nengo, Brian2, snnTorch, and Lava are candidate research tools, not installed dependencies or evidence. No spiking proof of concept was added to the validated predictor because the current scientific blocker is reliable detection/calibration, not a demonstrated need for spike encoding.

## Required target-validation sequence

1. Add a target build with defined compiler flags, no fast-math equivalence assumption, map file, and actual RAM/Flash report.
2. Replace host libm helpers with declared MCU/FPGA approximations and rerun all traces, including the failed random-model stress.
3. Bound dropout counters, session count, checkpoint size, and all calibration/entity tables.
4. Measure MCU cycle latency and energy for prediction, rejected update, and accepted update separately; report sample rate and instrument method.
5. Repeat on a small FPGA sequential/unrolled implementation and report resource utilization and timing closure.
6. Connect physical sensors/motor only in an isolated research rig with independent safety controls. Passive software tests never authorize actuation.
7. Compare analog/spiking variants against the same information, accuracy, calibration, update, latency, and energy controls before claiming a neuromorphic advantage.

Machine-readable numerical results are in `../reports/p8/numerics.json`; final verification and limitations are consolidated in `P8_FINAL_REPORT.md` and `../reports/p8/test_results.json`.
