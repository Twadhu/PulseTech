# P8 research roadmap: twelve months and three years

## Decision gate at project start

P8 ends with **Redesign**, not deployment. The roadmap therefore begins with detection/context redesign and independent validation, not hardware scaling. Advancing to MCU/physical-rig stages requires a reviewed Stage 1 package and explicit go/no-go evidence; failure paths remain valid research outcomes.

## Twelve-month experimental roadmap

### Months 1–2: reproduce, audit, and redesign the information contract

**Work**

- Reproduce frozen P7/P8 heads and final artifacts in a clean checkout.
- Add independent session/block diagnostics for temporal dependence, context shift, and decision margins.
- Separate a stable diagnostic reference from any adapting predictor; evaluate shadow/frozen-model alternatives without using test labels.
- Define recording-, bearing-, and physical-unit identity requirements for all future data.

**Measurements and exit gate**

- No fault sequence or unauthorized abnormal sample changes normal statistics or weights.
- Chronological rollout matches the independent replay test exactly.
- Final-seed thresholds remain untouched; new candidates are selected only on new training/calibration/development partitions.
- A preregistered redesign evaluation either meets all primary criteria or records which trade-off remains.

**Stop condition:** if leakage/state ownership cannot be independently verified, do not collect target hardware performance claims.

### Months 3–4: dependence-aware context calibration

**Work**

- Compare sample-wise, session/block, and context-conditioned residual calibration at matched false-alarm operating points.
- Test conservative, sensitive, and frozen-reference variants with identical observations/actions/health and learning regions.
- Extend stress scenarios to longer normal runs, abrupt bias, gradual drift, compound disturbances, and sensor-health ambiguity.

**Measurements and exit gate**

- Report per-seed and pooled detection counts, per-context intervals, coverage by normal/fault class, and matched-FA curves.
- Predeclare the next held-out seeds before evaluation.
- Require simultaneous false-alarm/miss/coverage and physical-prediction noninferiority criteria; do not select the best final threshold.

**Failure path:** publish the operating-point frontier and simplify the architecture if added context state does not improve held-out results.

### Months 5–6: new real-data and controlled acquisition protocol

**Work**

- Acquire or obtain recordings with verified bearing/physical-unit identities and enough normal units for source/target disjointness.
- Pre-register recording/unit splits before feature extraction or calibration.
- Begin a shadow-mode low-power motor/sensor protocol with controlled actions, normal transitions, sensor faults, and independently labeled physical conditions.
- Retain direct transfer, persistence, no-weight-adaptation, and context-only controls.

**Measurements and exit gate**

- Public machine-readable identity/split audit; no source/target unit overlap.
- Repeated controlled action sequences with synchronized action and sensor timestamps.
- Physical prediction, deviation evidence, and adaptation outcomes reported separately.
- Independent safety interlock and raw-data archive verified before any actuation experiment.

**Failure path:** if independent-unit data cannot be obtained, restrict claims to condition transfer and do not substitute recording splits for bearing/unit splits.

### Months 7–8: MCU target implementation and numerical hardening

**Work**

- Select an MCU board/toolchain; produce float32 and integer/approximation builds with map files.
- Replace host-only libm dependencies with declared approximations and test rounding/saturation behavior.
- Address the random-model Q16 event-gate divergence; evaluate wider state/accumulation and decision-margin quantization without loosening tolerances after results.
- Implement bounded session storage and checkpoint integrity.

**Measurements and exit gate**

- Target trace equivalence for prediction, auxiliary evidence, alarm, authorization, and update decisions.
- Actual RAM/Flash usage, cycle-latency distributions, and board-level energy with measurement method/uncertainty.
- Separate prediction, rejected-update, accepted-update, calibration, and communication costs.
- The failed random-model probe remains visible even if the trained reference passes.

**Go/no-go:** hardware advance requires target evidence, not host-C inference. No analog/spiking conversion is needed to complete this stage.

### Months 9–10: controlled physical experiments and FPGA comparison

**Work**

- Run shadow-mode physical-unit-disjoint normal/action/fault experiments using the frozen software/MCU model.
- Implement a small FPGA sequential MAC baseline and only limited channel/feature unrolling justified by measured bottlenecks.
- Compare MCU and FPGA at matched precision, information, model quality, and sample throughput.

**Measurements and exit gate**

- FPGA timing closure at a declared clock; measured LUT/DSP/BRAM, latency, and trace equivalence.
- MCU/FPGA energy comparisons include I/O and conversion overhead or state exclusions explicitly.
- Physical prediction and detection confidence intervals account for repeated recordings within units.
- No autonomous machinery control is enabled by advisory model outputs.

**Failure path:** if FPGA control overhead exceeds its benefit, retain the MCU baseline and record the negative result.

### Months 11–12: independent replication, synthesis, and next-stage decision

**Work**

- Freeze code/data manifests and repeat the complete evaluation from clean worktrees.
- Arrange an independent reproduction by a researcher who did not select candidates or thresholds.
- Prepare a technical report/artifact and, if warranted, a manuscript on calibration/adaptation or fixed-point event-gate stability.
- Review whether any mixed-signal hypothesis is justified by a measured digital bottleneck.

**Year-one exit criteria**

- Independent reproduction of data splits, metrics, and target traces.
- A defensible Advance/Redesign/Reject decision for the redesigned statistical architecture and each hardware pathway.
- No unsupported independent-bearing, causal, energy, latency, medical, or safety claims.
- A Stage 2/3 continuation request based on measured results, real BOM quotations, and institutional requirements rather than invented costs.

## Three-year research roadmap

### Year 1: statistical reliability and target ground truth

The twelve-month program above establishes the next valid reference: context/dependence-aware detection, verified adaptation authorization, independent physical-unit data, and measured MCU/FPGA numerical/energy behavior.

**Decision at year end**

- **Advance:** frozen statistical criteria pass on independent units and target numerical evidence is reproducible.
- **Redesign:** prediction remains useful but detection/calibration or numerical stability fails; retain the software/reference foundation and revise the mechanism.
- **Reject a pathway:** a candidate depends on leakage, offers no defensible improvement over controls, or hardware overhead eliminates its hypothesized advantage.

### Year 2: controlled adaptive systems and architecture comparison

**Research aims**

1. Run longitudinal controlled motor/sensor experiments across operating contexts, legitimate transitions, sensor faults, and gradual physical changes.
2. Evaluate frozen diagnostic references versus jointly adapting predictor/detector models for contamination resistance and retention.
3. Compare conventional MCU, event-scheduled digital, and limited FPGA implementations at matched task quality.
4. If justified, implement an isolated spiking or local-plasticity scheduling prototype without modifying the validated predictor's scientific controls.
5. Begin a separate NeuroSafe feasibility discussion only under its own governance; do not reuse industrial performance as medical evidence.

**Year-two measurable outcomes**

- Multi-unit, longitudinal datasets with pre-registered splits and complete provenance.
- Detection/calibration evaluated over time and units, not only pooled sample counts.
- Measured energy/latency/memory Pareto fronts at matched prediction and detection quality.
- An explicit report of what event-driven or spiking representations gain and lose in accuracy, coding latency, memory, calibration, and implementation complexity.

**Decision at year end:** select at most one conventional and one neuromorphic/mixed-signal hypothesis for deeper investigation. Stop any representation that cannot match the digital baseline's task quality and verification discipline.

### Year 3: hybrid feasibility and reusable architecture validation

**Research aims**

1. Test a small analog/mixed-signal temporal-state, MAC, or local-plasticity structure only if Year 2 identifies a stable bottleneck and device hypothesis.
2. Quantify device mismatch, drift, precision, ADC/DAC overhead, and retraining/calibration requirements against the digital implementation.
3. Demonstrate reusable integration contracts on a second industrial context or rig while keeping MachinePulse industrial branches independent.
4. Produce a long-term custom-silicon feasibility assessment only if system-level measurements support it.
5. Release reproducible software, numerical traces, metadata schemas, and negative results subject to dataset/IP licensing review.

**Year-three exit criteria**

- Independent replication of the reusable architecture on at least two physical contexts or units with pre-registered metrics.
- Matched-quality system-level evidence for any claimed hardware advantage, including conversion and control overhead.
- A documented decision for each pathway: conventional MCU, FPGA, event-driven digital, spiking, analog/mixed-signal, and custom silicon.
- No assumption that a custom chip is desirable if the small digital workload already meets requirements.

## Cross-year governance and reproducibility requirements

- Immutable controls and dated acceptance contracts precede final evaluation.
- Training, calibration, development, and final evaluation remain separate; labels never tune final thresholds.
- Every experiment preserves seeds, recording/unit identities, chronological state semantics, checkpoints, dependency versions, and raw machine-readable results.
- Failed candidates, strict xfails, and unsupported claims remain visible.
- NeuroSafe stays advisory and separately validated; software tests never establish medical or physical safety.
- IP review and publication planning consider the extensive prior art before making any novelty claim.
- Funding amounts, supplier quotations, and hardware performance are added only when obtained from real sources.
