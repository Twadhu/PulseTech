# Open-World Causal Physical Intelligence

**Claude Research Mission 05 - preservation archive**

> Partial mathematical advance; simulation evidence only; no production integration or physical validation.

## Scientific summary

The study combines open-law hypotheses, a sequential claim gate, and active physical experiments. Its report concludes that the claim gate and open-law model help turn some wrong names into abstentions, but the main diagnostic target was missed and the method is not ready for real motors.

Reported results include:

- Confident errors on held-out unlisted faults: 9%, versus 45% for the previous greedy method; the preregistered target was below 5% and was missed.
- Exact diagnosis of known faults: 74%, versus 96% for the previous method; reported cost was about twice as high.
- No false alarm was reported in 140 healthy episodes, but seven of eleven preregistered criteria were missed.
- The right new law was named in 48 of 48 cases where one was named, but the guarantee only covers unknown laws in the assumed class. Load-dependent friction caused 11 of 26 confident errors on held-out faults in world A.
- In the different-physics world B, confident errors were 12.9% on unlisted faults and 10% on known faults.
- The planner itself did not explain the gain: the report says the plain greedy planner with the same claim rule performed similarly on errors and found more fault components.

The study is synthetic. It provides no physical bench, target-board, hardware-energy, or universal diagnostic-superiority evidence. Its mathematical guarantees are conditional on the model and noise assumptions; preserve the counterexamples, negative findings, and seven missed preregistered criteria.

## Correction notice

`ERRATUM_MISSION04_NOISE_BOUND.md` records the supplied Mission 05 report's correction to four Mission 04 impossibility-bound applications associated with [PulseTech PR #22](https://github.com/Twadhu/PulseTech/pull/22). The notice does not modify PR #22 or claim that its conditional theorem or unrelated results are universally invalid.

## Archive layout

- `originals/` contains the 11 supplied files, byte-for-byte.
- `extracted/` contains the 69 regular files from the source ZIP, retaining its `open_world_causal_intelligence/` root folder.
- `.gitattributes` disables line-ending conversion so archival bytes remain recoverable on Windows checkouts.
- `SHA256SUMS.txt` covers every file under `originals/` and `extracted/`, plus `.gitattributes`. It intentionally excludes the README, provenance, erratum, and itself.

The original `SHA256SUMS (1).txt` is retained unchanged under `originals/`. Eighteen of its 19 entries match when the recorded historical path aliases are resolved. Its `verification/README.md` entry has no matching file in the source ZIP, incoming directories, or Downloads; it was not invented. Other manifest paths resolve to the archive's `docs/`, `results/`, and `verify/` directories.

## Reproduction and integrity

The source ZIP passed CRC validation and safe-path/symlink checks. The standalone results JSON and preregistered configuration are byte-identical to their archived counterparts. The original code and results are preserved independently from the ZIP.

The original reproduction instructions request Python 3.11+ and a single-seed run of seed 7001. The reproduction record in `PROVENANCE.md` distinguishes checks run in this mission from author-reported results and documents a Windows multiprocessing limitation. Large benchmark sweeps were not run.

No `LICENSE`, `COPYING`, or `NOTICE` was supplied. The archive does not add or imply a license. No motor-control, NeuroCore, or NeuroSafe production integration is included.
