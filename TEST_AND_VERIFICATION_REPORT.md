# Test and verification report

Targeted checks. No large benchmark was repeated and no method was tuned.

## 1. Tests

31 tests pass (contract 12, memory 5, identifiability 3, live adapter 6, Fix 1 cases 5). The 6 original tests of Fix 1 pass on the vendored source as well. The suite was run in the working copy and again from the unpacked ZIP in a new virtual environment.

| required check | where | result |
|---|---|---|
| both Fix 1 regression cases (motors a/10006, c/10204) | `tests/test_fix1_cases.py`, `tests/data` | pass: both records that once stopped the program now end in `no_hypothesis_fits` |
| second defect of Fix 1 (screen fails with non-finite values) | not reproducible from a healthy simulator; covered by the original Fix 1 tests, which were run again on the vendored source | 6 of 6 original tests pass |
| known counterexamples | `demos/`, `tests/test_memory.py`, `tests/test_identifiability.py` | reproduced, not repaired |
| empty hypothesis list | `test_empty_hypothesis_list`, demonstration f6 | `no_hypothesis_fits`, no statement, no proposal |
| non-finite candidates | `test_non_finite_result_is_discarded`, `test_candidates_are_finite_and_shares_add_up` | result discarded as `numerical_failure` |
| deterministic replay | `test_same_records_same_answer` | same `result_sha256` twice in separate processes |
| incomplete cause sets | demonstrations f2, d6, d9 | `partial_identification` with open alternatives |
| no unauthorised change of a reference | `tests/test_memory.py` | 80 of 80 requests denied; no file written; request unchanged |
| adapter failures | `tests/test_contract.py`, `samples/03` to `08`, `12` | explicit state, never a statement |
| frozen files unchanged | hashes in `vendor/VENDORED.json`; checked before every computation | equal |
| simulator not visible to the module | `test_simulator_and_truth_are_not_loaded` | none loaded |

## 2. Agreement of the adapter with the frozen loop

Pilot: in 246 of 246 episodes the adapter, which sees only the stored records, made the statement of the frozen loop that had run on the simulator. In the 20 demonstrations the same holds (`adapter_equals_frozen_loop` in each `truth.json`), and the six archived two-fault cases reproduced their stored score and verdict.

## 3. Preregistered pilot

Plan: `results/PILOT_PREREGISTRATION.json`. Notes on the interruption and a gate defect found by the pilot: `results/PILOT_NOTES.md`. Results: `results/pilot_summary.json`.

New in this package: Fix 1 chooses the experiments and mission 04 reads the same records. 246 episodes, 6 fresh simulated motors, 41 families (`results/pilot_summary.json`).

* **H1 was not confirmed.** Supported statements were wrong in 10 of 44 cases (22.7 %), unsupported ones in 43 of 153 (28.1 %). Difference -5.4 points, 95 % interval -20 to +9. The archive had suggested 5 % against 30 %. Much of that came from easy listed faults: 278 of its 436 supported statements. On the same families as the pilot the archive has 22 of 158 (13.9 %) against 194 of 633 (30.6 %). The interface therefore gives **no** "corroborated" grade.
* **H2: no effect.** The physically correct sign of the heat source changed none of 30 scores in the five families where it could matter (6 errors with either sign).
* **Error rates of Fix 1 are in line with the archive:** two faults 43 of 150 confident errors (28.7 %, archive 25.0 %), one fault 5 of 72, healthy 5 of 24. All five false alarms belong to "room warms and load steps".
* The adapter repeated the statement of the frozen loop in 246 of 246 episodes.

## 4. Exact differences between the historical methods and this integration

| topic | historical | here |
|---|---|---|
| Fix 1 | plans experiments on the simulator | same engine and settings, reads stored records in their order. Same statement in every compared case |
| Mission 06 (frozen) | chooses its own experiments | reads the experiments that Fix 1 chose; optional comparator |
| Mission 05 R2 | updates its belief after each experiment | one update with all records. A singular matrix counts as "outside the model" (repair of the two-fault round) |
| Mission 04 | chooses its own experiments | reads the same records; the voltmeter experiment is unknown to it and is left out |
| missing readings | not foreseen | rows are taken out of the evidence. A gap in speed is interpolated for the heat balance only |
| clock | starts at zero | start of the first record is subtracted |
| units and ranges | internal units | converted and checked; refusal outside the range |
| cooling reconstruction | not displayed | sign of the heat source corrected in `umil/temporal.py` only (C-14) |
| status | verdict kinds | mapped to the contract states; methods that conflict give `contested` |
| memory studies | own harness of each study | same classes, one common visit model |

Error rates of the historical studies therefore do **not** apply to the comparators here. For the shared records only the pilot counts.

### Incidents during this work

* The input gate first refused a legitimate record in which the encoder reported -20.5 rad/s. The limit is now -100 rad/s and a passive record of one bin is accepted. The pilot found this (C-30).
* `umil/methods.py` was edited once while the pilot was running. The edit was taken back before any new process read it; the frozen loop and the adapter agree in every episode.
* After the pilot one relation rule was changed for later use: "one of these places" from a comparator now counts as `compatible` when it contains the stated place. The pilot was evaluated with the rule it ran with.
* Demonstrations were run twice because of these two changes. The overall status changed in two: f4 from `insufficient_data` to `unresolved` (gate) and d3 from `contested` to `candidate_set` (relation rule). The statement of the primary method changed in neither d3 nor any other case that had one.

## 5. Source identity

Sources, commits and hashes: `vendor/VENDORED.json`. Values in `archive/benchmarks.json` carry the SHA-256 of the file from which they were read. The delivered packages of all earlier studies were compared with their recorded hashes at the end of this work: unchanged.

## 6. Not verified

* physical motor, bench, sensors, microcontroller
* Windows and macOS. Only Linux with Python 3.13 was used; the code has no platform-specific call that we know of
* integration into Studio 2.0 itself
* more than two simultaneous mechanisms
* calibration of posterior shares
* any check by a person outside the project
