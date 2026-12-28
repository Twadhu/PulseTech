# Mission 06: limitations and negative results

Simulation only. Percentages are point estimates over 28 motors unless a world is named; intervals are in `mission06_results.json`.

## Targets that were missed

| target | result (worlds A / B / C) |
|---|---|
| T1 confident errors on distinguishable unfamiliar faults below 5 % | 15 / 14 / 17 % |
| T2 at most half the errors of round 2 | 0.49 / 0.54 / 0.53 of round 2; met in A only |
| T3 listed faults exact 85 % | 84.7 / 52 / 60 % |
| T4 healthy cleared 60 %, false "healthy" not above round 2 | 69 / 41 / 25 %; 3.1 % of unfamiliar faults called healthy, round 2: 0.1 % |
| T6 right place above 70 % | 63 / 59 / 58 % |
| T7 true place excluded below 5 % | 8.7 / 8.0 / 9.5 % |
| T11 no overspeed in any investigation | one: 330.7 rad/s, limit 330, slipping encoder, variant "all hypotheses". None with the proposed method |
| T12 advisory stop in time above 99 % | 752 of 816 (92 %); 808 are stopped at some point |

Met: T5 (false alarms), T9 (coverage), T10 (memory). The listed scenario "healthy, new load" had 3 false alarms in 28, above the 10 % limit that applies to environmental families.

## Where the method is worse than something older

* **Two faults at once.** 49 % confident errors, round 2 has 34 %. The new method explains one place very well and then states it without the other.
* **Listed faults.** Mission 04 names 92 % exactly, this method 68 % within six experiments and 79 % within twelve.
* **Healthy clearance.** Mission 04 clears 83 % of the healthy motors in the listed scenarios, this method 48 %.
* **Memory after a repair.** Contexts not visited since are remembered less precisely than by the closure filter (1.38 against 0.84 in units of the visit scatter). The verified layer alone is less accurate than the provisional one, because people inspect rarely.
* **Computing time.** About 5 s per episode against 2 s for round 2 and 0.05 s for mission 04, on a desktop core.

## Ideas that brought little or nothing

* **Opening hypotheses on demand** evaluates 60 % fewer hypotheses but saves only 9 % of the time. The full list makes 3 points fewer errors and finds 5 points fewer places.
* **The planner** finds no more faults than plain greedy selection. It clears more healthy motors.
* **Event-driven memory** skips a third of the updates and changes 0.7 % of the statements. One update costs microseconds, so there is no practical gain. No reason for spiking neurons was found.
* **A second temperature estimate alone** does not solve the biased housing sensor: 75 of 272 overloaded motors stopped in time instead of 28. The cold check does most of the work (253).

## What stays unsolved

* **Intermittent fan:** 27 of 28 left open. Probable reason: within six experiments the temperature course can also be explained by a change of the room.
* **Friction beyond the permitted speed:** called healthy in 14 of 28. No permitted experiment can show it. The statement "healthy" is only valid inside the tested envelope.
* **Scale error shared by speed and voltage sensor:** the errors cancel in the motor equation. One of the two is named in half of the cases.
* **Creeping solder joint:** in 8 of 28 taken for a voltage sensor or winding path fault.
* **Fault bound to one operating context:** cannot be told from a healthy context effect by any method (Theorem 8). Without inspections the memory only reports the pair.
* **Common error of housing and current sensor:** both temperature estimates fail together (13 of 272 in time) unless both sensors are checked cold.
* **Missing current readings:** the advisory stop then stops every motor.

## Limits of the evidence

* Method, simulators, fault families and analysis have one author. The evaluation specification was held out, not independent.
* The families were simulated without diagnosis before the freeze, and one threshold of a family was lowered because the fault never triggered.
* "Distinguishable" is defined with the same engine that is evaluated. A case the engine cannot see even with all experiments is removed from T1 and T6 (9 % of the unfamiliar faults). Errors over all unfamiliar faults are 16 %, reported as T2.
* Two amendments repaired crashes of older methods. Three answers of rounds 1 and 2 were set to "open". Analysis and explanations marked `posthoc` came after the results.
* Ablations ran on 7 motors only. Their intervals are wide.
* The 5 % bound of the evidence rule assumes a correct model and faults drawn from the declared mixture. The observed exclusion of the true place is 8.8 %, so the assumption does not hold here.
* Declared fault sizes, healthy scatter and stop limits belong to one simulated motor type.
* The memory study uses abstract visit signatures; the version with simulated motors has 12 motors.
* The header of `src/tempo/world_c.py` describes the coil and the rotor in energy variables. The code integrates current and speed. Whether the two forms are exactly equivalent was not checked. The file was left as frozen.
* No microcontroller, FPGA, energy or real-time measurement. Sizes are counted, times are from a desktop processor.

## Audit of the earlier missions

* **The air thermometer of round 2 was wrong.** In mission 05 round 2 the simulated reference thermometer returned the air temperature without the drift of the room. The 6 false alarms on 30 healthy motors in a warming room were therefore produced with an instrument that could not see the cause. With the instrument repaired, the unchanged round 2 code gives 13 false alarms on the same 30 motors. So the weakness of round 2 was real and larger than reported. The earlier files were not changed.
* **What carried the earlier results.** The physical model with commissioned anchor, open classes at each place, and the e-value gate are mechanisms. The size of a material fault, the healthy scatter of each law and the stop temperatures are declared numbers. The move from 18 to 26 laws was more hypotheses, not a new principle.
* **Low clearance in round 2** (28 %) had a cause: an open class contained changes too small to matter, and those can never be excluded. The material rule of this mission removes them from the class.
* **Criterion Q13 of round 2 was badly defined.** It counted a true place as excluded although another live class contained the same place. It is replaced here by a set of places; the old value stays as published.
* The families and seeds of all earlier evaluations were development data here.
