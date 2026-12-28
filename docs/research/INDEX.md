# Independent research archive: WCRM and Zone Learning

**Status: research preservation only. Draft, not production.** This archive is intentionally independent of the existing stacked research pull requests. Do not merge, port, or activate either method until a separately authorized evaluation.

| Study | Original report | Code and configurations | Original results | Evidence and conclusion |
| --- | --- | --- | --- | --- |
| WCRM | [PDF](wcrm/MachinePulse_WCRM_Research_Paper.pdf), [editable Markdown](wcrm/MachinePulse_WCRM_Research_Paper.md) | [verification script](../../experiments/wcrm/wcrm_verification.py) | [JSON](../../reports/wcrm/wcrm_verification_results.json) | Conditional mathematical proofs; 2,000 exact enclosure checks, 2,000 quantized checks and 500 suffix-identity checks. Replayed here with byte-identical JSON. No diagnostic benchmark, physical validation or hardware measurement. |
| Zone Learning | [PDF](zone_learning/Zone_Learning_Research_Report%281%29.pdf) | [original ZIP](../../experiments/zone_learning/Zone_Learning_Code%281%29.zip), [source mirror](../../experiments/zone_learning/source/README.md) | [aggregate JSON](../../reports/zone_learning/zone_learning_results%281%29.json) | Reported simulation, not blind replication; original and fresh splits. Author rejects zones as main engine; friction optional after real-motor testing. |

Read the [provenance manifest](PROVENANCE_MANIFEST.json), [WCRM reproduction](wcrm/REPRODUCIBILITY.md), and [Zone reproduction](zone_learning/REPRODUCIBILITY.md) before running anything.

## Design and limitations

WCRM is a protected reference-set contraction mechanism using explicit bounded-error nuisance witnesses; the proposal is conditional on valid physical envelopes and identifiability. It does not claim benchmark superiority. Zone Learning uses integer difference-bound matrices and monotonic-fault assumptions, and reports important negative results: a simpler commissioned-temperature chart wins on slow wear when its law is right, cooling performance fails targets, a single invalid reading can cause lasting alarms, and wrong-cause targets were missed. Neither system is physically validated, integrated or authorized for control.

Zone ZIP: full original, including configs, source, tests, preregistration, all per-run results and plots. Source/config/docs/tests are mirrored byte-for-byte for browsing; generated results and plots are not duplicated outside the original archive, except the separately supplied aggregate JSON. No standalone Zone integration guide was attached. The original README and report section 9 explicitly prohibit integration in the incompatible environment.

## Relationships (read-only references)

- [NeuroCore anchored #13](https://github.com/Twadhu/NeuroCore/pull/13), head `ef444a1d25f5911923c93a3e8bfa922c6b21eca3`.
- [PulseTech anchored #18](https://github.com/Twadhu/PulseTech/pull/18), head `05867a1a615395f05848e00980de66f5bd014259`.
- [PulseTech physical corrections #19](https://github.com/Twadhu/PulseTech/pull/19), head `a670b9da9eb8ad3d1a977cea0bd6ffad4a20c3f2`.
- [NeuroSafe](https://github.com/Twadhu/neurosafe-safetygate) is outside the scope of this archive.

The draft branch starts from PulseTech main `959cd0765c5ced600812b57c1acd73ba93d42585`, which contained only README.md when inspected. No other branch is merged or updated. Prior closure-study results and ongoing integration are unaffected. Keep the research status and original results intact.
