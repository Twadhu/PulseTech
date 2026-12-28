# Fix 1: two crashes of the frozen version

Use this version for the integration. It replaces the code of the round, not its results. No threshold, prior, search limit or scoring rule was changed.

| | Cause | Behaviour now |
|---|---|---|
| 1 | No hypothesis could be fitted to the data (every fit left the valid range). The list of fitted hypotheses was empty; `extend` in `pairs.py` took a maximum over it. The planner and the safety check read the same list. | The investigation ends: `kind = "ambiguous"`, `components = None`, `ended = "no hypothesis fits"`. No further experiment is proposed. An earlier statement is not kept. |
| 2 | Second opening in `pairs.py`: the screen met infinite numbers and raised `ValueError`. Only the first call was guarded. | This screen is skipped, the pairs fitted so far stay. The same holds if the reference pair is missing from the screen. |

Changed files: `src/tempo/pairs.py`, `src/tempo/investigate.py`, `src/tempo/bench.py` (evaluation only). Their hashes are in `configs/FIX1.json`.

## Evidence

* Both crashes were reproduced before the change. Defect 1: motors a10006 and c10204. Defect 2: motor a10007 with the faulty simulator of the invalid first run, the only place where it was ever seen.
* `tests/test_fix1.py`: 6 tests. All fail with the frozen code and pass now.
* `experiments/check_fix1.py`: 103 stored episodes repeated on all 24 motors, among them all 29 with an open second level at the end. The 101 episodes without a crash are identical in every stored field except computing time.
  The two crashed ones now end regularly as "open". This is how they were counted before, so the main results of the report do not change. Result: `results/two_unknowns/fix1_check.json`.
* The other 1,265 episodes were not repeated. The new branches act only where the frozen code raised an exception.

## What this does not repair

* The diagnosis is not better. All targets that were missed are still missed.
* After fix 2 an investigation goes on and may give a wrong answer where it crashed before. In the reproduced case it names one of the two faults only: an error by the scoring rule, formerly counted as "open".
* "No hypothesis fits" is a finding: the motor does something that the model cannot describe, or a measurement is broken. Show it to a person. Never treat it as healthy or as "try again".
* `src/tempo6` is the byte-for-byte copy of mission 06 for comparison. It still crashes on a10006. Do not integrate it.
* Compiled code can still be stale after an edit of `mechanisms.py` (simulator only). Delete all `__pycache__` directories after an edit.
