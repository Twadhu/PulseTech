# Counterexamples and limitations

Each entry can be reproduced from this package or from the named study. n = episodes unless stated.

## Diagnosis

| id | case | what happens | evidence |
|---|---|---|---|
| C-01 | current and voltage readings droop together | Fix 1 names current sensor and encoder with a supported statement. Wrong. Mission 04 reports a misfit | `demos/two_faults/f5_common_cause`; group: 41 of 48 confident errors |
| C-02 | room warms and load steps at the same time, no fault | false alarm "cooling or thermistor" | `demos/temporal/t4_room_and_load`; 20 of 23 false alarms in the archive |
| C-03 | two faults that hide each other | Fix 1 26 of 96, mission 04 83 of 96 confident errors | archive, group "pair, hiding" |
| C-04 | magnet and thermistor both faulty | only the magnet is named; the candidate list is led by "current sensor + magnet", which is wrong | `demos/diagnosis/d9_multiple` |
| C-05 | hot winding and a fan that recovers | only the resistance is named. Mission 04 names both | `demos/diagnosis/d8_partial` |
| C-06 | cooling lost in cycles | Fix 1 undecided, frozen mission 06 says "nothing found". Two simpler methods name cooling | `demos/temporal/t2_varying_cooling` |
| C-07 | slow housing sensor | undecided; truth inside the 95 % bounds in 60 of 93 bins only | `demos/temporal/t1_delayed_sensor` |
| C-08 | unknown gain error of the voltage sensor, mission 04 with greedy planning | 19 of 30 confident errors | archive `m04/outside` |
| C-09 | exact twin motor | identical readings, no method can decide | `UNIFIED_MATHEMATICAL_INTELLIGENCE.md` section 5 |
| C-10 | faulty motor called healthy | 19 of 1,176 faulty episodes with Fix 1, 46 with mission 04, 2 with mission 05 R2 | archive |
| C-14 | sign of the heat source in the material rule for cooling | the frozen rule counts additional heat as *stronger* cooling. Physically it acts like weaker cooling | `vendor/fix1/src/tempo`, `tempo6`. Frozen code unchanged; corrected only in the display of the reconstruction. With the correct sign none of 30 pilot scores changed (H2) |

## Memory

| id | case | what happens | evidence |
|---|---|---|---|
| C-20 | fault in one context | closure filter misses 431 of 690 fault visits and learns 38 % of the fault | `results/memory_lab.json` |
| C-21 | slow fault, causal memory | provisional layer follows 38 % of the fault. Alarms remain, because the verified layer does not | same |
| C-22 | frozen reference | 1,531 false alarms in 6,400 healthy visits | same |
| C-23 | WCRM with a fault step above the declared bound | interval misses the true healthy shift and gives no warning (steps 0.2, 0.4, 0.8; bound 0.10) | same |
| C-24 | certified memory | UNKNOWN in all 180 healthy frames of the development seed; true reference outside the certified set in 3 of 180 frames under mismatch | same |
| C-25 | second fault hides 80 % of the first one | the alarm stays silent in 59 % of fault visits with inspections, 99.7 % without | mission 06 round 2 report (simulated visits), not rerun here |

## This package

| id | case | what happens |
|---|---|---|
| C-30 | encoder with a large offset at standstill | the first version of the input gate refused the record (-20.5 rad/s, limit -20). Found by the pilot; limit widened to -100 |
| C-31 | support by a second method | is not proof. Preregistered pilot: supported statements wrong in 10 of 44, others in 43 of 153; difference not distinguishable from zero. Same places named by both methods and still wrong: 8 of 31 |
| C-32 | same answer on other library versions | not guaranteed; the hash may differ |

## General limitations

* One machine type, one motor size range (factor 4 around the nominal values), five channels.
* Simulator and inference model were written by the same group. The simulator is richer, but blind spots can be shared.
* Experiment programme, fault families and evaluation were written inside the project. This is not an independent validation.
* Up to two mechanisms. Three or more were not tested.
* Posterior shares are conditional on priors and noise model and are not calibrated probabilities.
* Research code. One worker needs about 0.25 GB and seconds to a minute per request; there is no real-time guarantee.
* No energy, speed or silicon measurement of any hardware exists.
