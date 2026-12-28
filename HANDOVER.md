# Handover to the Studio 2.0 developer

## Integrate now

| item | how | note |
|---|---|---|
| `diagnose`, `reconstruct` | `umil.adapter.run(request)` or `python -m umil run` | separate process with a time limit; keep it out of the user-interface thread |
| `identifiability` | same call | below one second of computation; needs only the commissioning values |
| `archival_replay` | same call, works without numpy | show the label `ARCHIVAL REPLAY - NOT LIVE` |
| schemas | `schemas/*.json` | JSON Schema 2020-12 |
| twelve sample messages | `samples/` | seven of them are refusals or failures; use them as test cases |
| figures | `visualization/*.svg`, `captions.json` | show the scope line with every figure |

First step: display `samples/01_diagnose.response.json` and the seven refusals in the application. Then call the adapter.

## Needs optional dependencies or extra work

| item | what is missing |
|---|---|
| live engines | numpy, scipy, numba (`requirements.txt`). Without them the adapter answers `dependency_unavailable`; archive and capabilities still work |
| comparators `mission05r2`, `mission06_frozen` | included; each adds seconds. `mission06_frozen` is a research comparator and does not belong in the application |
| real records | the experiment programme must be run on a bench and the motor commissioned (13 values with covariance). A public data set cannot simply be fed in |
| gated runtime of mission 07 | copy the rule (signed right, epoch, sequence number), not the scalar signal model |

## Must remain experimental

* Every diagnosis. The numbers are conditional on a simulated motor model.
* Two-fault search. Confident errors: 25.0 % of 672 dual-fault episodes. Primary target missed.
* Protected memory and WCRM certificates. Laboratory only; no connection to the diagnosis exists.
* Any proposal of an experiment. It needs a person.

## Do not

* turn `posterior_share` into a "confidence" gauge, or average it over methods
* show agreement of two methods as a mark of quality; a preregistered pilot did not confirm that (10 of 44 against 43 of 153 errors)
* replace `contested`, `unresolved` or `no_hypothesis_fits` by the first candidate
* show `no_material_deviation` as "safe" or "healthy" (19 of 1,176 faulty episodes ended that way in the archive)
* connect the output to an actuator, NeuroSafe or SafetyGate
* edit `vendor/`; the hash check will stop the module

## Not on GitHub when this was written

Mission 05 round 2, mission 06 round 2 and Fix 1 exist only in the delivered packages. All pull requests listed in the matrix were open and not merged.
