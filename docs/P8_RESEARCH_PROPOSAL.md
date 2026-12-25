# University research and funding proposal

## Reliable adaptive physical intelligence: calibrated prediction under shift, with embedded numerical ground truth

### Status of this proposal

This proposal is based on executed P6–P8 experiments, not a promise of deployment readiness. The P8 scientific decision is **Redesign**: the conservative candidate passed six of seven frozen synthetic criteria but missed 77.047822% of deviations, and no candidate passed all criteria. The embedded reference is a verified host-side numerical artifact, not a validated physical device.

The proposed program is worthwhile precisely because it separates a reusable, testable computational foundation from the still-unsolved problems of reliable detection, adaptation, calibration, and hardware efficiency.

## 1. Research problem and significance

Adaptive physical intelligence requires a system to predict how an observed physical process evolves, use action/history and operating context, revise local models without forgetting earlier behavior, and express when its evidence is unreliable. Industrial condition monitoring is a demanding initial setting because normal operating transitions, sensor dropout, drift, abrupt faults, and gradual degradation can produce similar residual patterns.

The central research question is deliberately narrower than “build an intelligent machine”:

> Can a compact, hardware-oriented predictive-memory architecture maintain useful multi-step and cross-condition prediction while producing deviation evidence that remains calibrated under temporal dependence, context shift, sensor faults, and contamination-resistant online adaptation?

The question matters for reusable edge intelligence, but current evidence does not justify autonomous actuation, medical inference, or safety claims. All outputs remain advisory research signals.

## 2. Established foundation and actual results

### What NeuroCore currently implements

- An immutable P7 `EventPredictiveMemory` with fast/medium/slow state, delayed action features, a shared readout, context/entity residual adapters, health-masked event-gated NLMS, residual-variance estimation, bounded adapter leakage/norm control, and deterministic checkpoints.
- A separate P8 `ReliableDeviationMonitor` with RMS/MAD scales, entity fallback, instantaneous/sequential/CUSUM-like evidence, an auxiliary P7/persistence prediction, abstention, explicit learning authorization, normal-only empirical intervals, and live resource accounting.
- Scalar float64/float32 and saturating Q16.16 references, portable C99/host driver code, versioned observation/diagnostic schemas, synthetic stress scenarios, and real-data transfer experiments.
- Advisory-only integration. P8 does not replace NeuroSafe's CSP/LDA baseline or SafetyGate and grants no machine-control authority.

### What P6 failed to achieve

The unchanged P6 path reproduced balanced accuracies of **0.5129448424 on CWRU** and **0.4991558880 on Paderborn**, with missed-fault rates of **0.96563574** and **0.95330113**. Recording names were used as context keys, partitioning learned state by recording and preventing the advertised shared transfer. Independent defects included unused timescales in prediction, magnitude-dominated surprise, absolute-target rather than residual updates, and learning/state injection under zero health. P6 is therefore not evidence of useful physical intelligence, but its failure does not falsify action-conditioned prediction generally.

### What P7 demonstrated

P7 established a compact research candidate rather than a deployment system:

- H8 RMSE **0.111564**, unseen-condition RMSE **0.055946**, retention RMSE **0.035523**, update frequency **0.321960**.
- False alarms **0.115000**, missed deviations **0.731258**, coverage error **0.255510**.
- Direct-transfer balanced accuracy **0.923182 (CWRU)** and **0.986067 (Paderborn)**.
- P7 numerical array payload **6,064 B** combined persistent/transient in the original reference accounting, with **30 prediction MACs**; energy not measured.

P7 preserved low-update prediction and useful direct transfer, but detection/calibration and CWRU normal prediction were inadequate. Removing event gating improved H8 only slightly while updating 98.7772% of eligible samples, supporting retention of sparse adaptation as a research mechanism rather than claiming it is energy-efficient on hardware.

### What P8 improved and failed to improve

The final frozen evaluation used seeds `1009, 20011, 30017, 40009, 50021`, length 512, nine candidates, and normal-source calibration only.

| Final conservative metric | P8 result | Frozen target | Outcome |
|---|---:|---:|---|
| False-alarm rate | **0.0407855990** | < 0.05 | Pass |
| Missed-deviation rate | **0.7704782240** | < 0.40 | **Fail** |
| Auxiliary coverage error | **0.0201749881** | < 0.10 | Pass |
| H8 RMSE | **0.0941439606** | ≤ 0.1171418290 | Pass |
| Update frequency | **0.2953601318** | ≤ 0.40 | Pass |
| Unseen RMSE | **0.0469471886** | ≤ 0.0615401838 | Pass |
| Retention RMSE | **0.0223771807** | ≤ 0.0390750465 | Pass |

The conservative monitor improved false alarms, empirical auxiliary coverage, and prediction metrics but was worse than P7 at missed deviations. Sequential/CUSUM candidates reduced misses below 0.40 on the final aggregate only with false alarms around 0.38–0.41 and unacceptable coverage/prediction degradation. The 50% tradeoff candidate reached 0.411779 missed but 0.225653 false alarms and also failed H8/unseen constraints. This is a real operating-point trade-off, not a threshold-tuning opportunity on the held-out set.

Real-data context calibration was more useful than weight adaptation on CWRU (balanced accuracy 0.991525 versus 0.975628 selective adaptation), while direct P7 remained strongest on Paderborn. No independent-bearing validation was available. These results support further context-shift research, not a universal detector claim.

The conservative reference uses **7,344 B** combined numerical arrays and **34 prediction MACs** before expanded sessions. Host C float64 matched scalar Python exactly on the declared 2,000-step probe. Trained-model Q16 maximum prediction error was **0.00013788405** with no counted saturation/overflow/update mismatch, but a separate random-model adaptive stress failed after event-gate divergence with error around **0.066676**. Hardware numerical readiness is therefore promising but incomplete.

## 3. Contributions, established methods, and open hypotheses

### Established methods reused—not claimed as new algorithms

- Median absolute deviation and robust residual normalization.
- EWMA residual variance and multi-timescale filtering.
- NLMS local adaptation and bounded/leaky adapter updates.
- CUSUM-like and multi-timescale sequential evidence.
- Empirical/conformal-style residual quantiles under explicitly limited temporal/shift assumptions.
- Selective prediction/abstention and normal-only adaptation authorization.
- Fixed-point saturation, wide accumulation, and explicit rounding.

The engineering contribution is the traceable separation and evaluation of these components around a compact predictive-memory system, with reproducible numerical and integration contracts. No broad novelty claim is made for calibration, CUSUM, conformal prediction, NLMS, or fixed-point arithmetic.

### Narrow hypotheses for funded research

1. **H1 — Context-specific residual models:** recording-disjoint, context-conditioned calibration can reduce false alarms without the sensitivity collapse caused by a global persistence-heavy auxiliary predictor.
2. **H2 — Adaptation/decision separation:** freezing diagnostic reference state during adaptation, or maintaining a contamination-resistant shadow model, can preserve fault contrast better than adapting the same residuals used for detection.
3. **H3 — Temporal calibration:** dependence-aware calibration over blocks/sessions can produce more honest empirical intervals than sample-wise quantiles, at a disclosed compute/memory cost.
4. **H4 — Event-driven implementation:** sparse updates can reduce measured MCU/FPGA work and energy at matched accuracy relative to always-on updates; the sign and size of any gain are open empirical questions.
5. **H5 — Limited local plasticity:** memory-local digital adapter updates can reduce data movement without changing algorithmic decisions; analog or spiking variants are optional comparisons, not assumptions.
6. **H6 — Precision/stability envelope:** decision-margin-aware quantization and bounded nonlinear approximations can prevent the observed Q16 event-gate divergence across a wider declared model/input envelope.

Each hypothesis has a falsification path. Failure is publishable negative evidence when controls and artifacts are preserved.

## 4. Why physical hardware is required

Software traces can verify arithmetic and chronological behavior but cannot measure:

- MCU cycles, memory-mapped I/O cost, interrupt jitter, actual RAM/Flash, or energy per prediction/update.
- Sensor front-end noise, synchronization, quantization, dropout, and drift under controlled physical conditions.
- FPGA timing closure, DSP/BRAM/LUT utilization, or the real benefit of parallelism at this small workload.
- Device mismatch, leakage, time-constant variability, and conversion overhead for analog/mixed-signal mechanisms.
- Closed-loop action effects. Passive CWRU/Paderborn recordings cannot establish them.

Physical experiments must include independent safety controls and initially run in shadow mode. Hardware is needed to test efficiency and causality claims, not to make the current detector deployable.

## 5. Why MachinePulse and how NeuroSafe remains separate

MachinePulse is an appropriate initial application because it provides bounded multivariate signals, meaningful operating contexts, real cached datasets, sensor-health problems, and a future motor/sensor rig for controlled action experiments. It permits quantitative prediction, detection, adaptation, and resource controls without requiring a medical claim.

NeuroSafe remains a separate long-term research application with its existing advisory boundary. Generic prediction/uncertainty interfaces may be evaluated only after industrial reliability improves. NeuroCore P8 does not replace its CSP/LDA or SafetyGate, does not issue wheelchair/robot commands, and does not use software regression success as medical evidence. Any future NeuroSafe research requires its own datasets, ethics/governance, validation, and safety case.

## 6. Staged hardware program and exit criteria

| Stage | Work | Measurable exit criteria |
|---|---|---|
| 1. Portable software reference | Preserve P7 controls; redesign context/diagnostic calibration; complete Python/C/fixed-point traces | Frozen seed/split contract; independent rollout/leakage audit; all intended regressions run; every primary target either passes or has a documented failure; numerical failures retained |
| 2. MCU implementation | Float32 and integer/approximation variants; target toolchain; cycle and energy instrumentation | Bit/trace equivalence on declared probes; actual RAM/Flash map; measured latency distributions and energy for predict/reject/update; no unreported saturation/overflow; no host-to-target extrapolation |
| 3. Physical sensor and motor experiments | Shadow-mode sensor acquisition, controlled normal/action/fault protocols, synchronized ground truth | Recording-disjoint and physical-unit-disjoint splits; repeated controlled action effects; preregistered detection/prediction criteria; independent safety interlock; raw data and metadata archived |
| 4. FPGA implementation | Sequential and limited-unrolled Q16/approximation designs | Timing closure at declared clock; measured LUT/DSP/BRAM and latency; trace equivalence including adaptation decisions; comparison against MCU at matched information and precision |
| 5. Hybrid analog-digital feasibility | Small isolated state/MAC/local-plasticity test structure with digital reference | Device variability and drift reported; accuracy/calibration compared with digital baseline; conversion overhead included; no system-wide efficiency claim from a kernel alone |
| 6. Long-term custom silicon investigation | Only if prior stages identify a stable computational bottleneck | Reproducible system-level energy/latency advantage at matched task quality; verified interfaces/checkpoints; fabrication decision based on evidence rather than architectural novelty |

Stage progression is conditional. P8 currently remains in Stage 1 with host-C evidence; Stage 2 has not been entered experimentally.

## 7. Laboratory requirements

### Minimum research setup

- One supported MCU development board with debug/cycle-counter access and a host interface.
- A current/voltage measurement setup suitable for board-level energy comparisons, with documented bandwidth and sampling uncertainty.
- A compact vibration/acquisition sensor front end and a controllable low-power motor/sensor rig with mechanical guarding and independent emergency stop.
- A logic analyzer or oscilloscope for synchronization/timing ground truth.
- Existing workstation, preserved datasets, version-controlled experiment metadata, and isolated data storage.

### Preferred additions

- At least two physically distinct motor/bearing/sensor units to support unit-disjoint validation.
- Multiple sensor types/ranges and programmable operating contexts, fault inserts, and action sequences.
- A higher-resolution power analyzer and environmental monitoring for repeated energy/drift experiments.
- An FPGA development board compatible with the chosen open/proprietary toolchain, plus a timing-closure and trace-capture workflow.
- Access to an analog/mixed-signal test facility only after Stage 4 identifies a justified device hypothesis.

Copilot's detailed industrial motor test-bench engineering remains independent. This program specifies computational and measurement requirements rather than duplicating that design.

## 8. Prototype bill of materials (no prices or supplier claims)

| Category | Minimum prototype | Preferred prototype | Purpose / verification |
|---|---|---|---|
| MCU | One board with hardware debug and cycle counter | Second board/revision for cross-target checks | Target builds, trace equivalence, latency/energy |
| Debug and timing | Debug probe and one logic analyzer/oscilloscope | Multi-channel synchronized capture | Action/observation alignment, interrupt and update timing |
| Power measurement | Current/voltage measurement front end with logging | Calibrated power analyzer plus environmental log | Prediction/update energy with uncertainty, not inferred from software |
| Sensing | One vibration sensor and acquisition front end | Multiple ranges/types plus reference sensor | Noise, drift, dropout, cross-sensor transfer |
| Physical rig | Guarded low-power motor, mount, independent emergency stop | Two or more physical units with interchangeable bearing/load conditions | Controlled action effects and physical-unit-disjoint evaluation |
| FPGA | Not required initially | One board with sufficient DSP/BRAM and debug I/O | Sequential/unrolled numerical comparison and timing closure |
| Storage and versioning | Existing workstation and redundant experiment storage | Dedicated data/metadata archive | Reproducible raw traces, checkpoints, and audit artifacts |
| Mixed signal | None | Facility access after Stage 4 | Device-level feasibility only; no premature chip claim |

No funding amount, supplier quotation, lead time, or hardware performance is invented. A funding application should obtain real quotations and institutional overhead guidance after the minimum/preferred scope is selected.

## 9. Evidence-based funding justification

Funding is requested for resolving measured limitations rather than scaling an unproven detector:

- P8 exposes a quantified detection trade-off that software threshold tuning did not solve.
- Context-only calibration and weight adaptation have different, dataset-dependent effects, making controlled context/adaptation experiments scientifically necessary.
- Host numerical equivalence is strong on declared traces, but the random-model Q16 failure identifies a specific target for approximation and stability research.
- The small operation/state budget makes MCU-first measurement feasible without a large initial hardware program.
- Physical-unit-disjoint and controlled-action data are unavailable in the current cache, so new recordings are necessary for the next valid inference.
- Preserved negative results and machine-readable artifacts reduce duplicated effort and make stage funding auditable.

The appropriate funding outcome is a validated or falsified set of narrow hypotheses with open artifacts—not a promised product, medical system, patent, or publication.

## 10. Publication directions

Potential directions, contingent on results:

1. Dependence-aware calibration and deviation evidence for adaptive physical predictors under context shift.
2. The effect of normal-only adaptation on anomaly decision boundaries, including negative CWRU/Paderborn results.
3. Numerical stability of event-gated adaptive predictors under fixed-point quantization, including decision divergence rather than only output RMSE.
4. Matched-information MCU/FPGA evaluation of sparse predictive-memory updates, with energy measured rather than inferred.
5. A reproducibility artifact covering chronological rollout, normal-only authorization, split identities, and embedded trace equivalence.

No publication acceptance or novelty guarantee is implied. A negative architecture comparison can be useful if the controls and analysis are rigorous.

## 11. Intellectual property and prior-art considerations

- MAD, EWMA, CUSUM, NLMS, conformal prediction, selective prediction, fixed-point arithmetic, spiking networks, and event-driven computation have extensive prior art. P8 does not claim them as inventions.
- Before any patent assessment, perform a professional claim-level search across predictive maintenance, adaptive residual calibration, event-gated local learning, and embedded/neuromorphic implementations.
- Preserve commit timestamps, experiment provenance, dataset licenses, and third-party software licenses. Cached dataset use does not imply redistribution rights.
- Keep academic publication and IP review timelines coordinated; public disclosure can affect patent options depending on jurisdiction.
- Evaluate only narrow implementation combinations if a defensible inventive step is later identified. No such determination is made here.

The detailed experimental schedule is in `P8_RESEARCH_ROADMAP.md`; scientific limitations and reproduction commands are in `P8_FINAL_REPORT.md`.
