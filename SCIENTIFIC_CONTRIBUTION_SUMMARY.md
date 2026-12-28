# Scientific contribution summary

NeuroCore & MachinePulse. State of December 2026. All results come from simulation unless stated otherwise.

## Question

A machine is measured with a few cheap sensors. Something deviates. Which causes are consistent with the measurements, which are not, and when must a system say that it does not know?

## What was achieved

1. **Diagnosis as model comparison.** For a brushed DC motor, unknown faults are represented as a place in the physical balances plus an unknown law or function of time. The method names a place without having seen the fault before.
2. **Active diagnosis.** With a known fault list, mission 04 names the exact cause in 586 of 640 episodes (91.6 %, 40 simulated motors) with 4 confident errors. From the passive record alone it solves 35 of 640. The gain comes from the experiments.
3. **Two unknown faults at once.** The search over pairs lowers confident errors from 36.9 % to 25.0 % of 672 episodes (24 motors) compared with the version for one fault. In 25.9 % it names one fault and leaves the rest open.
4. **Protection of the healthy reference.** In 40 simulated machine lives a plain average learns 86 % of a slowly growing fault and misses 2,402 of 2,600 fault visits. Causal memory misses 121 and writes none of the fault to its verified layer.
5. **Limits that can be computed.** For a common scale error of the current and voltage channels there is an exact twin motor with identical readings. No algorithm can separate them; a current clamp or a known weight can. The same calculation ranks additional sensors.
6. **One interface.** The methods now run on the same records behind a versioned interface with explicit states for "not decided", "contested" and "outside the model".

## The preregistered pilot

New in this package: Fix 1 chooses the experiments and mission 04 reads the same records. 246 episodes, 6 fresh simulated motors, 41 families (`results/pilot_summary.json`).

* **H1 was not confirmed.** Supported statements were wrong in 10 of 44 cases (22.7 %), unsupported ones in 43 of 153 (28.1 %). Difference -5.4 points, 95 % interval -20 to +9. The archive had suggested 5 % against 30 %. Much of that came from easy listed faults: 278 of its 436 supported statements. On the same families as the pilot the archive has 22 of 158 (13.9 %) against 194 of 633 (30.6 %). The interface therefore gives **no** "corroborated" grade.
* **H2: no effect.** The physically correct sign of the heat source changed none of 30 scores in the five families where it could matter (6 errors with either sign).
* **Error rates of Fix 1 are in line with the archive:** two faults 43 of 150 confident errors (28.7 %, archive 25.0 %), one fault 5 of 72, healthy 5 of 24. All five false alarms belong to "room warms and load steps".
* The adapter repeated the statement of the frozen loop in 246 of 246 episodes.

## What did not work

* The primary target of the two-fault study was missed.
* Common-cause sensor errors: 41 confident errors in 48 episodes. Mission 04 has none there.
* 23 false alarms in 192 healthy episodes, 20 of them when the room warms and the load steps together.
* Mission 04 makes fewer confident errors with two faults overall (17.6 %) by abstaining more often.
* No benefit of spiking computation was found in any of our studies.
* Certified adaptive memory answered UNKNOWN for 95.7 % of healthy frames.

## What is new in our view, and what is not

Bayesian model comparison, Gaussian process disturbances, observability analysis and active experiments are established. Our contribution is their combination for faults with an unknown law at a known set of physical places, the "at least this place" statement, the separation between provisional and verified reference, and a public record of failures. We do not claim absolute novelty; a systematic review by the university partner is part of the next phase.

## Why a laboratory is needed

No number above has been checked on a physical motor. Noise, wear, temperature gradients and friction are richer than any simulator that we wrote ourselves. The first bench test can refute the central assumption: that eleven places and four balances are enough.
