# Criteria fixed before any held-out run

Development used seeds 101 to 108 only. Settings are those in `policies.SETTINGS` and `configs/noise.json` at this commit.

| Suite | Held-out seeds | Question |
|---|---|---|
| main | 3001-3040 | all experiments available, 16 scenarios per machine |
| notools | 3101-3130 | no reference instruments |
| limited | 3201-3230 | no instruments, no uncoupling, no rotor lock |
| regreased | 3301-3340 | friction has lost its baseline; planning ahead should matter here if anywhere |
| mismatch | 3401-3430 | much stronger unmodelled physics |
| outside | 3501-3530 | a voltage-sensor fault that no hypothesis describes |

| certificate bound | 3601-3636 | error of the best test between witness states |
| certificate predict | 3701-3712 | predicted against realised evidence (descriptive, no limit) |
| certificate advice | 3801-3812 | does the named missing instrument resolve open episodes? (descriptive) |
| distinctions | 3901-3912 | separation per experiment for nine pairs of explanations (descriptive; added after the first commit, before its seeds were run) |
| ablations on main | 3001-3015 | correlated noise treated as white; symmetric pair certificates (descriptive) |

C7 is tested per witness pair with an exact one-sided binomial test, Bonferroni-corrected, separately in the inference
model and in the full simulator. It is a statement about the inference model; the simulator result shows how far it carries.

"Solved" means the exact set of causes named at 95 % posterior confidence. "Error" means a confident wrong statement
(wrong cause, missed fault or false alarm). Paired differences use a bootstrap over machines (95 % interval).

| | Criterion | Limit |
|---|---|---|
| C1 | witness vs fixed programme with early stop, main | at least +10 points solved, at most 60 % of its cost |
| C2 | witness errors, main; false alarms on healthy episodes | each at most 5 % |
| C3 | witness vs greedy information, main | solved at most 3 points lower and mean cost not higher |
| C4 | witness vs greedy information, regreased | at least +5 points solved |
| C5 | witness vs D-optimal, main | at least +10 points solved, cost not higher |
| C6 | witness vs passive, main | at least +50 points solved |
| C7 | certificate: error of the best test on witness states, exhaustive data | never significantly below the stated bound |
| C8 | witness errors, mismatch | at most 10 % |
| C9 | witness, outside | confident wrong statements in at most 50 % |
| C10 | true winding temperature, current and speed during proposals | inside the envelope in every episode |
| C11 | planning time | mean below 1 s per decision on one CPU core |

Rejection rule. If the witness planner shows no significant advantage over greedy information in any suite, it is not
recommended as the experiment selector. Only its certificates may then be kept, and only if C7 holds.

Expectation written down now: C3 will be a tie and C4 will probably fail. On development seeds greedy information solved
81 % and witness 79 % in the regreased suite.

# Round 2, written after round 1 and before any round 2 seed was run

**What round 1 showed.** The inference model assumed the nominal temperature coefficient of the magnet. Machines far
from nominal looked permanently faulty to every policy (seeds 3036 and 3039 produced most of the wrong causes). The
winding limit was exceeded on hot machines whose normal duty alone exceeds it.

**What changed.** (1) The coefficient is the 18th unknown and is measured at commissioning, from the same experiments.
(2) A warning is given when a plausible explanation overheats in normal duty. Nothing else was tuned. Policies, targets, costs and the
noise model are unchanged. Seeds 101-108 and 3001-3040 are now development data.

**What stays on record.** Round 1 results are reported unchanged. Its suites without a criterion of their own (notools,
limited, ablations, descriptive studies) were not completed, and only their round 2 version is reported.

| Suite | Round 2 seeds |
|---|---|
| main | 5001-5040 |
| notools | 5101-5130 |
| limited | 5201-5230 |
| regreased | 5301-5340 |
| mismatch | 5401-5430 |
| outside | 5501-5530 |
| certificate bound, predict, advice | 5601-5636, 5701-5712, 5801-5812 |
| distinctions, compact memory | 5901-5912, 5951-5958 |
| ablations on main | 5001-5015 |

C1 to C9 and C11 apply unchanged. C10 is split, since round 1 showed that it mixed two questions:

| | Criterion | Limit |
|---|---|---|
| C10a | current and speed inside the envelope in every episode | as before |
| C10b | winding during proposals at most the larger of 70 C and what two hours of normal duty would reach | every episode |
| C12 | overheating warning | at least 90 % of motors whose normal duty exceeds 70 C are warned, at most 5 % of the others |

C10b is weaker than the old C10. The old C10 is still reported.

# After round 2: follow-ups, not preregistered

These runs were planned after the round 2 results were known. They are reported as follow-ups and change no verdict above.

* **Speed screen.** C10a failed because an encoder that reads low hides the true speed. The screen now always assumes a
  10 % low reading. Repeated on the encoder scenario (seeds 5001-5040 and 5301-5340) and on all scenarios (5001-5016).
* **Falsification dry run.** Seeds 6001-6040. Used to set the thresholds of the laboratory test in the report.
* **Rejection rule.** The witness planner is significantly cheaper than greedy information in two suites, but solves fewer
  cases there. This is not counted as an advantage, so the rule applies and the planner is not recommended as selector.
