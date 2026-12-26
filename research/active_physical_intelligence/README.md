# Active Physical Intelligence and Witness Cuts research archive

This is a preservation-only archive of the supplied Active Physical Intelligence study. It does not integrate the research prototype into MachinePulse, NeuroCore, NeuroSafe, or SafetyGate production code.

## Contents

- `originals/` preserves all seven supplied files byte-for-byte.
- `extracted/source/active-physical-intelligence/` contains the source, tests, experiment definitions, configurations, and results.
- `extracted/mathematical_verification/` preserves the separate mathematical-verification archive.
- `extracted/report_assets/` contains the report Markdown and figures.
- `.gitattributes` disables Git text conversion within this archive so Git's system `core.autocrlf` setting cannot alter preserved source bytes.
- `PROVENANCE.md` records source mapping, archive validation, result consistency, and tests run.
- `SHA256SUMS` covers the originals and extracted files.

The standalone `experimental_results.json` is a consolidated wrapper with `round1`, `round2`, `follow_up`, and `exact_rank` sections. Its `round2` section equals the source ZIP's `results/experimental_results.json`; the other sections equal the corresponding embedded round-one, follow-up, and exact-rank JSON files. The differing JSON shapes are intentional scope differences, not conflicting measurements. Both originals are preserved.

## Reported findings and limits

The source report and results are simulation evidence only:

- In the round-two main suite, Greedy Information named exact causes in 91.6% of cases and Witness Cuts in 89.5%. The reported difference favors Greedy by 2.0 percentage points; Witness Cuts is not universally superior and the report rejects it as the experiment selector.
- The preregistered re-greased criterion also failed: Witness Cuts solved 3.3 percentage points fewer cases than Greedy Information, against a target of at least 5 points more.
- For an unmodeled voltage-sensor fault, confident wrong verdicts were about 53% for Witness Cuts and 63% for Greedy Information. The round-two Witness criterion for unknown-fault confident errors failed at 53.3%.
- The round-two current/speed envelope criterion failed: the highest true speed was 344 rad/s against a 330 rad/s limit. A post-round-two, narrowly scoped encoder follow-up with a 10% low-reading margin reduced the reported peak from 337 to 304 rad/s with no violations in that follow-up; the report states this repair had only that one test. It does not erase the earlier failures.
- Round one remains in the record: an assumed magnet temperature coefficient produced confident false fault diagnoses, and the largest reported speed was 340 rad/s against the 330 rad/s limit. The later commissioning measurement and overheating warning are a documented correction, not a basis for discarding round one.
- The narrower round-two winding criterion passed only relative to the normal-duty comparison: 0 of 17,584 episodes exceeded that bound. The warning identified all 83 motors whose normal duty exceeded 70 °C, with 26 unnecessary warnings among 2,267 others. This does not establish that all proposals were inside every safety limit.
- The certificate is conditional on the model and experiment assumptions. Round two reported corrected p-values of 0.89 in the inference model and 0.12 in the full simulator, with only 32 decisions per pair in the latter. The report retains the round-one certificate failure.
- Compact memory used 760 bytes but achieved 75.0% exact causes versus 90.6% for the full calculation on 128 held-out episodes; both produced the same verdict in 82.0%. The report notes that this comparison partly favors the full method.
- The report also records that the proposed planner's synergy did not improve decisions, correlated-noise modeling and a stricter guarantee did not help in the tested comparisons, and a spiking planner was rejected without claiming a hardware advantage.

The supplied report, preregistration, results, and figures preserve the negative findings, invalidated round, acceptance failures, and theoretical qualifications. These results do not establish performance on real motors or universal diagnostic superiority.

## Licensing

No explicit license for this research package was identified. The archive preserves the supplied materials and does not grant downstream reuse rights.
