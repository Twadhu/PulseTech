# Unified mathematical intelligence

What the studies compute, what they share, where they contradict each other, and which statements survive when they are put together. Values and denominators: `archive/benchmarks.json`. Per study: `RESEARCH_INTEGRATION_MATRIX.json`.

## 1. The common object

A motor is described by four balances (figure 02): voltage, torque, winding heat, housing heat. Commissioning gives a healthy parameter vector with covariance. A fault is a deviation at one of eleven **places** (friction, magnet, resistance, winding path, cooling, four sensors, air, load). The last two are benign.

All motor methods here are answers to one question: *which places need an extra term `u_c` to explain the records?*

| method | allowed `u_c` | number of places | output |
|---|---|---|---|
| Anchored diagnosis | constant, known list | 1 | ambiguity set |
| Mission 04 | constant, known list | 1 or 2 | cause, or "misfit" |
| Mission 05 R2 | static law of speed, current, temperature | 1 plus listed | place and law |
| Mission 06 | random function of time or delay | 1 plus listed | place, time scale, `u(t)` |
| Fix 1 | as mission 06 | up to 2, or "at least one" | places, candidate set |

For a place `c` with prior size `s_c` and kernel `k_tau`, the records have covariance `noise + B_c K_tau B_c'`, where `B_c` is the sensitivity of the readings to `u_c`. The evidence `log p(D|H)` follows from this Gaussian form with a Laplace step for the nonlinear parameters. A class is rejected at odds of 20 to 1 (3.0 nats).

The memory methods answer a different question: *may the healthy reference move?* Closure, zones, causal memory, certified memory, WCRM and mission 07 all act on the reference, none of them on `u_c`.

## 2. What can be shared

* healthy reference with covariance, bound to machine **and** maintenance epoch
* context identifier
* records with experiment name, unit and time
* the eleven places as common language
* the time course `u_c(t)`

What cannot be shared: posterior shares. Each method normalises over its own list. Averaging or multiplying them has no meaning, so the adapter compares places only.

## 3. Complementary parts

* **Mission 04 and Fix 1.** Mission 04 almost never makes a wrong statement on common-cause sensor errors (0 of 48) because it reports a misfit. Fix 1 is wrong there in 41 of 48. In pairs that hide each other it is the opposite: 86 % against 27 % errors.
* **Fix 1 and identifiability.** One says what the data favour, the other whether the data could decide at all.
* **Mission 07 and the memories.** The memories compute a proposal; mission 07 supplies the rule that only a signed decision may write it.

### The preregistered pilot

New in this package: Fix 1 chooses the experiments and mission 04 reads the same records. 246 episodes, 6 fresh simulated motors, 41 families (`results/pilot_summary.json`).

* **H1 was not confirmed.** Supported statements were wrong in 10 of 44 cases (22.7 %), unsupported ones in 43 of 153 (28.1 %). Difference -5.4 points, 95 % interval -20 to +9. The archive had suggested 5 % against 30 %. Much of that came from easy listed faults: 278 of its 436 supported statements. On the same families as the pilot the archive has 22 of 158 (13.9 %) against 194 of 633 (30.6 %). The interface therefore gives **no** "corroborated" grade.
* **H2: no effect.** The physically correct sign of the heat source changed none of 30 scores in the five families where it could matter (6 errors with either sign).
* **Error rates of Fix 1 are in line with the archive:** two faults 43 of 150 confident errors (28.7 %, archive 25.0 %), one fault 5 of 72, healthy 5 of 24. All five false alarms belong to "room warms and load steps".
* The adapter repeated the statement of the frozen loop in 246 of 246 episodes.

## 4. Incompatible assumptions

| between | conflict |
|---|---|
| Mission 05 R2 and mission 06 | static law against function of time |
| Mission 06 and Fix 1 | one unknown mechanism against two |
| Closure and causal memory | a drift that closes in all contexts is learned by one and stays provisional in the other |
| WCRM and diagnosis | WCRM needs a declared bound on the fault step; no diagnosis can supply it |
| Mission 07 and the motor engines | integer scalar state against 13 real parameters |
| Fix 1 and three or more faults | outside its hypothesis list; not tested |

## 5. An exact limit: the twin motor

Let the current and voltage channels share one scale error `1+g` (common reference voltage). Compare with a motor whose sensors are perfect and whose parameters are

`K -> (1+g) K`,  `t_c, b, load, J -> (1+g)^2`,  `G_wh, G_ha, C_h, C_w -> (1+g)^2`,  `R` unchanged.

**Statement.** In the model, both motors give identical readings of current, voltage, speed and housing temperature for every speed programme.

**Proof.** Write `i' = (1+g) i`, `V' = (1+g) V`.
Voltage: `V' = R i' + (1+g) K w`. This holds with the new `K`.
Torque: `(1+g) K i' = (1+g)^2 K i`, and the right side of the torque balance was scaled by the same factor.
Heat: all sources (`R i'^2` and friction power) and all conductances and capacities scale by `(1+g)^2`, so both temperatures obey the same equations. ∎

The computed difference is below 1e-14 in seven protocols (motor a/12031). Therefore **no** algorithm, network size or amount of such data can separate the two. A calibrated current clamp does (0.078 A difference at `g = -6 %`), and so does a known weight (0.051 A).

Priors still make one of the two more plausible, because the twin needs many parameters to move together. This is an assumption about motors, not evidence from the record.

## 6. What survives integration

| guarantee | survives? | condition |
|---|---|---|
| Evidence ratio 20 bounds the false rejection rate of a true hypothesis at 5 % | only under exact model, prior and noise | the simulator is richer than the model, so the bound is a design value |
| Twin motor result | yes | model equations |
| WCRM containment | yes, as algebra | declared step bounds are true. With a step of 0.2 against a bound of 0.10 the interval misses the truth without notice |
| No reference write without a signature (mission 07) | yes, as a tested rule | keys and people are trustworthy |
| Same input, same answer | yes | same library versions |
| Closure: faults are not learned | no | fails for a fault in a single context |
| "Certified" memory | no | containment violated under model mismatch |
| Coverage of the 95 % bounds of `u(t)` | no general statement | conditional on the right place; 60 of 93 bins in demonstration t1 |

## 7. Earlier claims that became weaker

* The numerical impossibility floors of early mission 04 work are withdrawn (erratum in PulseTech PR 23).
* Closure looked sufficient against fault learning. With a fault in one context it misses 431 of 690 fault visits.
* "Mission 06 handles unknown faults" holds for one mechanism. With two it made 36.9 % confident errors.
* Fix 1 lowers this to 25.0 %, but mission 04 has 17.6 % on the same families, and more abstentions.
* The material rule for cooling in missions 06 and Fix 1 has a **reversed sign for the heat source** (C-14). Frozen code is unchanged. With the correct sign none of 30 pilot scores changed (H2).
* The causal memory keeps its verified layer clean, but the provisional layer still follows 38 % of a slow fault.

## 8. Suitable for experiments only

Certified adaptive memory, WCRM, zone learning, frozen mission 06, and the reconstruction of `u(t)` at a place chosen by hand.

## 9. Why a larger network does not solve this

For a pair of causes the best possible accuracy is `Phi(d/2)`, where `d` is the distance of their signatures in units of the noise. "Voltage sensor reads low" and "magnet weaker" have a median of 0.14 nats in the passive record. The best possible decision is right in 60.2 % of cases. Networks with 1 to 256 hidden units reached 60.1 % down to 54.2 %. An independent voltage sensor raises the separation to 37.7 nats (figure 06).

Neuromorphic processing changes how a decision is computed. It does not add information.
