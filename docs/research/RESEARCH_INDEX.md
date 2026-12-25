# NeuroCore / MachinePulse research index

## Current integration

| Item | Record |
|---|---|
| Independent anchored-diagnosis implementation | [Study and reproduction commands](../INDEPENDENT_ANCHORED_STUDY.md) |
| Original independent report | [PDF](independent/NeuroCore_Independent_Research_Report.pdf) |
| Aggregate machine-readable results | [research_results.json](../../reports/independent/research_results.json) |
| Artifact provenance and verification | [Provenance](INDEPENDENT_RESEARCH_PROVENANCE.md) |
| P7–P8.3 critical review | [Scientific postmortem](P7_P8_SCIENTIFIC_POSTMORTEM.md) |
| Unified mathematical design and embedded path | [Unified architecture](UNIFIED_NEUROCORE_ARCHITECTURE.md) |
| P11 model corrections | Separate branch `research/p11-physical-model-corrections`; not merged here |

**Scientific decision: Partial advance.** Evidence is simulation-only. No scientific novelty, real-world diagnostic performance, complete fixed-point implementation, hardware readiness, measured energy, or control authorization is claimed.

## Previous research trail

| Stage | Primary report | Machine-readable evidence | What remains useful |
|---|---|---|---|
| P7 | [Final report](../P7_FINAL_REPORT.md) | [Summary](../../reports/p7/summary.json), [tests](../../reports/p7/test_results.json) | Predictive memory, multi-timescale state, health masking, selective/event-driven updates, resource accounting |
| P8 | [Final report](../P8_FINAL_REPORT.md) | [Summary/tests](../../reports/p8/test_results.json) | Adverse calibration evidence and separation of prediction from diagnosis |
| P8.1 | [Targeted recovery](../P8_1_REPORT.md) | [Summary](../../reports/p8_1/summary.json) | Residual-absorption diagnosis, context/fault confounding, local numerical ambiguity guard |
| P8.2 | [Physical observability](../P8_2_REPORT.md) | [Summary](../../reports/p8_2/summary.json), [information holdout](../../reports/p8_2/information_holdout.json) | Q16 single-source authority, explicit diagnostic states, structural counterexamples |
| P8.3 | [Active physical intelligence](../P8_3_REPORT.md) | [Active holdout](../../reports/p8_3/active_holdout.json), [summary](../../reports/p8_3/summary.json) | Information-matched excitation, robust fixed multisine control, event-versus-sample reporting |

The historical P8.2/P8.3 generator behavior remains the default. The optional `honor_context=True` path in `src/machinepulse/industrial/p8_2_information.py` enables the load-corrected comparison without rewriting published results.

## Independent result map

| Study | Stored artifact | Main caution |
|---|---|---|
| Oscillator holdout | [oscillator_holdout.json](../../reports/independent/oscillator_holdout.json) | Eight simulated seeds; published and corrected loads are distinct configurations |
| Oscillator information/rank | [oscillator_information.json](../../reports/independent/oscillator_information.json) | Model-based Fisher information, not a detection guarantee |
| Motor holdout | [motor_holdout.json](../../reports/independent/motor_holdout.json) | Exact, ambiguous, wrong, and undecided verdicts must remain separate |
| Motor structural identifiability | [motor_identifiability.json](../../reports/independent/motor_identifiability.json) | Magnet/encoder ambiguity depends on available independent sensing |
| Long healthy runs | [motor_long_normal.json](../../reports/independent/motor_long_normal.json) | Simulated machine-hours are not field evidence |
| Fault sizes and sensor ablations | [motor_sizes.json](../../reports/independent/motor_sizes.json), [motor_sensors.json](../../reports/independent/motor_sensors.json) | Detection varies strongly by fault type and information |
| Storage precision | [motor_precision.json](../../reports/independent/motor_precision.json) | Stored-value rounding only, not full integer arithmetic |
| Adaptation absorption | [absorption.json](../../reports/independent/absorption.json) | Supports separate fixed and adaptive memories |
| P11 defect checks | [p11_checks.json](../../reports/independent/p11_checks.json) | Corrected separately from anchored diagnosis |

## Minimal reproduction

Use the supplied integration guide: [GitHub integration guide](independent/GITHUB_INTEGRATION_GUIDE.md). The preserved verifier runs focused NeuroCore/PulseTech tests and one held-out seed per study, then compares every reproduced number with stored results. Do not rerun full historical sweeps unless a new scientific question requires them.

The local integration verification passed with zero differences at tolerance `1e-6` for motor seed `30011` and oscillator seed `20011`. Future researchers should use new output paths and never overwrite the stored artifacts.
