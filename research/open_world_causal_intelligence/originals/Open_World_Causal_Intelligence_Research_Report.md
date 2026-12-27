# Name a cause only when every other part has been cleared

Master Research Mission 05. Open-world causal physical intelligence and mathematical discovery of unknown faults. 26 December 2026. Simulation evidence only.

## 1. Result and verdict

> **Verdict: partial mathematical advance.** The new method made confident errors on 9% of faults it had never seen, against 45% for the previous greedy method. It found the right component in 57%, where the previous methods cannot name one at all. But it **missed the main target** of less than 5%, it diagnosed only 74% of known faults exactly (previously 96%), and it cost twice as much. Seven of eleven preregistered criteria were missed.

* **What works.** A name is given only after an unlisted fault at every other component has been rejected by its own sequential test. No false alarm in 140 healthy episodes. When a new law was named, it was the right one in 48 of 48 cases.
* **What does not.** The guarantee covers only unknown laws of the assumed kind. Friction that grows with *torque* is not of that kind, and caused 11 of the 26 confident errors on held-out faults in world A.
* **With different physics it gets worse.** In the second simulator confident errors rose to 13% on unknown and 10% on known faults.
* **My new planner is not the reason for the gain.** The same claim rule with the plain greedy planner did as well on errors and found more components. The open hypotheses and the claim rule do the work.
* **A correction to the previous study.** Its certificates of impossibility used the wrong noise bound and should not be used.

**Table 1. Final answers**

| Question from the mission | Answer |
|---|---|
| Strongest new mathematical result | Exoneration rule (Theorem 1), valid for any planner, together with the counterexample that shows why the obvious shortcut is not (5.3) |
| Most important equation | E<sub>k</sub> ≥ 1/α for every class k that contradicts the claim. The ingredients are known, their use on physical components with open laws is the contribution |
| Closest precedent | Consistency-based diagnosis with unknown modes (Reiter; de Kleer and Williams), and LISDD of June 2026 for locating missing physics |
| Strongest counterexample | Load-dependent friction: the true class was excluded in 20 of 20 motors |
| Most important open limitation | The guarantee holds inside the assumed class of laws. Nothing in the data warns when the true law lies outside |
| Smallest falsifying experiment | 20 blind runs on one small motor with a voltage divider as the unlisted fault (section 12) |
| Most useful part for the products | The claim gate with open laws, as advisory software |

## 2. What to do with this

* Use the claim gate and the open laws in research builds. They turn many wrong names into “not decided yet”.
* Do not replace the previous diagnosis for known faults. Run it beside the new one, and treat disagreement as “unknown”. That combination has not been tested.
* Before more simulation, let the open laws depend on **every** port variable of a component, and add a stop rule for a stalled or hot motor. Then repeat the test with new held-out families, because these are now used up.

## 3. The problem, stated precisely

A motor is a set of components. Each component is one constitutive law or one sensor. A fault is a component whose law is no longer the commissioned one. This is more specific than adding an arbitrary error to the state equation: an arbitrary error can explain everything and therefore blames nobody.

$$y_c=\varphi_c(x_c;\theta_c)+y_c^{*}\sum_{j=0}^{2}a_{c,j}\,(x_c/x_c^{*})^{j}+\mathrm{erratic}_c(t),\qquad z_u=h_u(\theta,a)+e_u,\quad e_u\sim N(0,\,C_u+V_v)$$

x<sub>c</sub> is the port variable of the component (speed for friction, current for the winding, the true value for a sensor). The reference quantities y*<sub>c</sub> and x*<sub>c</sub> carry the units, so every coefficient a is dimensionless and has a physical reading. There are 18 such coefficients at 9 components, and 663 hypotheses in total: healthy, known causes, pairs of known causes, one open law with or without a known cause, five kinds of erratic behaviour, and “anything”.

**Table 2. Seven situations that a single error term would mix up**

| What has changed | How it is written | What can be claimed at best |
|---|---|---|
| Healthy variation | small Gaussian scatter of every parameter **and every law coefficient**, plus load and room temperature | healthy |
| Known parameter change | one of 8 known causes, or two together | the exact cause |
| Missing mechanism | coefficients a at a physical component | component, and the law if its shape is separated |
| Sensor fault | coefficients a at a sensor, or erratic readings | sensor, and offset, gain or curvature |
| External disturbance | load level, slope and ripple; erratic torque | “load”, not a motor fault |
| Wrong model structure | “anything”: a very wide error on all channels | “nothing on the list fits” |
| Several at once | up to two known causes, or one known cause and one open law | the set. Two open laws at once are outside the model |

## 4. Three formulations and what became of them

**Table 3. Three genuinely different formulations**

|  | A. Distance to the library | B. Sparse law discovery | C. Component exoneration (selected) |
|---|---|---|---|
| Governing idea | Fit every listed cause. If the best fit is still bad, say “unknown” | Add physical terms one by one while the information criterion improves | Name a component only after every other component has been cleared by its own test |
| Equation | T = min<sub>h</sub> ‖z − h(θ<sub>h</sub>)‖² ≥ threshold | max log-likelihood − ½ k log n over 26 terms | E<sub>k</sub> ≥ 20 for every class k that contradicts the claim |
| Assumes | the unknown fault moves the data away from the library | the truth is a short sum of dictionary terms | the healthy scatter and the prior size of unknown laws |
| Guarantee | false rejection of known causes | consistency for many independent samples | P(claim that contradicts the truth) ≤ 5%, on average over the prior, for any planner |
| Fails when | an unknown fault looks like a listed one (C2) | two terms are nearly collinear, or the model is slightly wrong | the law is far outside the prior, or two components are open at once |
| Closest known method | chi-square test, open-set recognition | SINDy, discrepancy models | diagnosis with “unknown” modes, plus e-values |
| Cost per update | 1 fit per cause | ≤ 3 × 26 small solves | one matrix, 663 small solves, about 20 fits |
| Confident errors on unlisted faults, world A | 33%, and never names a component | 50% | 9% |

All three were run on the same data. A and B are not straw men: A keeps the closed library with the new experiment menu and a threshold calibrated on known faults, and B sees exactly the experiments that C selected.

## 5. Mathematical results

### 5.1 Problem A. When can an unknown fault be localised?

Integrate the healthy scatter out of the data. What remains is one reduced information matrix over the possible departures (H with a tilde in the formula). For components a and b with law spaces L<sub>a</sub> and L<sub>b</sub>:

$$D(a\,|\,b)=\tilde H_{aa}-\tilde H_{ab}\,(\tilde H_{bb}+\Lambda_b)^{-1}\tilde H_{ba}$$

* **Every** law at a can be told from every law at b if and only if the images of L<sub>a</sub> and L<sub>b</sub> meet only in zero.
* **Almost every** law at a can be told from b if and only if the image of L<sub>a</sub> is not contained in that of L<sub>b</sub>.
* If it is contained, a can never be named with this menu. Only the pair can.

The proof is one line of linear algebra: the ambiguous laws are the intersection, and a proper subspace has measure zero. The statement is local, because the matrix comes from a linearisation. The useful part is to compute it for a real menu. Figure 1 does this for four motors. The result matches intuition: from watching alone, a faulty voltage sensor cannot be told from a weak magnet or a wrong encoder. The full menu separates all of them. Only the heat path from winding to housing stays nearly invisible.

![Figure 1. Share (%) of random unknown laws of material size at the row component that are separated from every possible law of the column component by log 20 or more. Mean of four development motors, linearised at the healthy state.](figures/separation.png)

*Figure 1. Share (%) of random unknown laws of material size at the row component that are separated from every possible law of the column component by log 20 or more. Mean of four development motors, linearised at the healthy state.*

### 5.2 Problem B. When is a new explanation justified?

Each class k (a set of known causes plus one component with an open law) has a fixed prior mixture over its laws. Its e-value compares all other explanations with it:

$$E_k(t)=\frac{\sum_{h\notin k}\pi_h\,p_h(z_{1:t})/(1-\pi(k))}{\sum_{h\in k}\pi_h\,p_h(z_{1:t})/\pi(k)}$$

> **Theorem 1 (exoneration).** Let the truth be drawn from class k. Let experiments be chosen by any rule that uses past data only, and let the investigation stop at any time. If a claim is made only when E<sub>k'</sub> ≥ 1/α for every class k' that contradicts it, then the probability of ever making a claim that k contradicts is at most α. No correction for the number of classes is needed.

**Proof.** Under the mixture of class k, the ratio E<sub>k</sub> is a non-negative martingale with mean 1 in the filtration of the full data, because the planner's choice depends on the past only and cancels from numerator and denominator. Ville's inequality gives P(sup E<sub>k</sub> ≥ 1/α) ≤ α. A claim that k contradicts requires this event for the one class that is true. This proves the claim.

Three conditions deserve to be read slowly. The guarantee is an **average over the prior** of unknown laws. It covers **one** unknown mechanism, with or without known causes that the claim names. And the evidence is computed by a Laplace approximation of a non-linear model, so for the motor it is approximate. For one fixed law g the threshold must grow by ½‖g‖² plus the information capacity ½ log det(I + C<sup>−1</sup>BKB<sup>T</sup>). That is an identity, checked numerically, but it is expensive, so I do not use it for the claims.

Listed causes that compete with the claim are handled differently: the claim needs 95% posterior probability against them. Theorem 1 does not cover that part. A second, silent fault that the data do not favour does not block a claim; it is listed as “not verified”.

A law is **named** only if its shape holds 95% of the probability inside the component. Otherwise the verdict stops at the component. The named law carries a unit, a size with uncertainty, and predictions for every experiment not yet done. That makes it falsifiable. The penalty for complexity is the prior volume of the coefficients.

### 5.3 A trap: “remove the unknown signal” is not safe with a planner

A natural idea is to project the unknown signal out of the data and test what is left. This is how unknown-input observers and parity relations work, and it is valid for experiments fixed in advance. It is **not** valid when a planner sees the data. The coordinate that was thrown away still carries information about healthy scatter, and the planner uses it to choose what comes next.

> **Counterexample.** z<sub>1</sub> = c + d with unknown law c and healthy scatter d. The projection discards z<sub>1</sub>. The planner sets the sign u of the next experiment z<sub>2</sub> = u·d + noise to the sign of z<sub>1</sub>. The true cause is wrongly cleared in 60% of runs at a nominal 5%. With signs fixed in advance: 0.7%. With the full likelihood and the same planner: below 0.1%.

Theorem 1 uses the full likelihood for this reason. I consider this the most useful warning of the study, because active diagnosis with decoupled residuals is an obvious combination.

### 5.4 Problem C. Which experiment can prove me wrong?

> **Theorem 2 (blind spot).** If all listed hypotheses predict the same outcome law for experiment u, then u has zero expected information about them, for every prior, history and planning depth. A planner that knows only the list never pays for it, even if u would expose an unlisted fault with certainty.

The proof is immediate: the posterior equals the prior. The consequence is not trivial in practice. A reference voltmeter reads the terminal voltage, which every listed cause predicts in the same way as the built-in sensor. The previous planners would therefore have ignored it even if it had been offered. An open law at the voltage sensor makes it valuable at once.

The planner picks the experiment with the most progress towards clearing every component that still blocks the leading claim, per unit of cost:

$$u^{*}=\arg\max_{u\in\mathrm{safe}}\ \frac{1}{\mathrm{cost}_u}\sum_{L}\pi_L\sum_{k\ \mathrm{contradicts}\ L}\frac{\min\{\mathrm{KL}_u(L\,\|\,k),\ 1.5\,m_k\}}{m_k},\qquad m_k=\log\frac{1}{\alpha}-\log E_k$$

The gain is capped, so a rival that is already cleared earns nothing. Rivals that all remaining experiments together could not clear are set aside and reported as “not verified”. The gains are not additive. In a two-experiment example the information is 0 and 0.01 alone and 50 together. So the usual guarantee for greedy selection does not hold, and I do not claim it. A look-ahead over pairs gave no clear gain on 24 development cases and was dropped.

### 5.5 Problem D. What no method can do

> **Theorem 3 (price of openness).** Let a and b be two explanations with Gaussian outcomes and the same noise N. If a method names b's rival a with probability at most ε when b is true, then it names a correctly with probability at most Φ(z<sub>ε</sub> + √S), where S = d<sup>T</sup>N<sup>−1</sup>d is their squared distance over all permitted experiments. Choosing experiments adaptively does not help.

This is the Neyman–Pearson lemma applied to the full menu, and it is attained. With S = 1 and ε = 5% at most 26% of true cases can be named, with S = 9 at most 91%. So a low error on indistinguishable faults must be paid for with open verdicts. The matching cost bound is E[cost] ≥ kl(1−ε, ε) / max<sub>u</sub>(KL<sub>u</sub>/cost<sub>u</sub>).

**The earlier bound was wrong, and here is why.** The previous study stated that four pairs could not be separated below a certain error. I repeated each pair 400 times per side. The old test did better than its own “impossibility” bound in all four:

**Table 4. The discrepancy, resolved**

| Pair (motor) | Stated lower bound | Error of the old test | Real noise variance / assumed |
|---|---|---|---|
| friction vs friction+current gain- (5622) | 36.0% | 22.6% | 0.29 |
| current offset- vs resistance+current offset- (5627) | 46.0% | 44.5% | 0.33 |
| encoder scale+ vs resistance+encoder scale+ (5623) | 43.5% | 38.9% | 0.22 |
| healthy vs current gain+ (5601) | 41.8% | 38.4% | 0.54 |

The noise covariance contained allowances for model error. They are right for being cautious when claiming a separation. They are wrong for claiming that a separation is impossible. The correct statement needs two matrices, N<sub>min</sub> ≤ N ≤ N<sub>max</sub>: impossibility uses the lower one, achievability the upper one. The earlier check passed only because it had too few repetitions. **The impossibility certificates of the previous study should not be used.**

### 5.6 Problem E. Sequential rejection in practice

I tested Theorem 1 on the linearised motor with a hostile planner that always picks the experiment on which the best false explanation and the best true one differ most. In 250 runs per class the true class was wrongly cleared at most 1.2% of the time, against an allowed 5%. The method is conservative, as expected from Ville's inequality.

### 5.7 One matrix is enough

In the linear-Gaussian case the reduced matrix, one vector and one scalar hold the evidence for every hypothesis at once. The identity was checked on 200 random problems to 2 × 10<sup>−13</sup>. Memory is therefore quadratic in the number of departures and does not grow with the number of hypotheses or experiments. The only loss comes from curvature: an experiment folded in at one operating point cannot be re-linearised later. Section 9 measures it, and it is not small.

## 6. How it was tested

**World A** is the corrected motor simulator of the previous study. With all new effects switched off it returns the same readings, to nine digits, so comparisons are matched. **World B** was written separately: brush contact voltage, a magnet that follows the rotor temperature, bearing friction ~ speed<sup>2/3</sup>, separate iron torque, a quadratic load curve, three thermal nodes with natural convection, a different speed controller and a different integrator. Both pass an energy balance check within 1%. The diagnosis model is the same simple model for both, so world B is a test of model mismatch.

**Table 5. Fault families**

| Set | Content | Used for |
|---|---|---|
| Known | 16 scenarios of the previous study, 4 of them healthy | comparison with earlier figures |
| Development unknowns (5) | voltage sensor gain and offset, quadratic drag, contact voltage drop, thermistor gain | design. Reported apart |
| Held-out unknowns (14) | voltage sensor saturation and dropouts, current sensor dropouts and saturation, stiction, load-dependent friction, magnetic saturation, commutation loss, foreign heat source, failing fan, coupling slack; three combinations | final test only |
| Held-out healthy changes (3) | weak supply, pump-like load, new brushes | final test only |

Final runs: 20 motors in world A and 10 in world B, one episode per family and motor. Seeds, thresholds, metrics and eleven criteria were committed to the local repository before any held-out family was run. The protocol text speaks of 18 held-out families, but the code marked 17 (14 faults and 3 healthy changes). That is a counting error in the text, and no family was dropped. I stopped the first start after 9 minutes because the log showed invalid numbers. No result had been written. I repaired the numerical guard and restarted with everything else unchanged. Later the last block (motors 7017 to 7020) stopped with a division by zero. I repaired that and ran only this block again, after I had seen the summary of the first block. Two motors run again with the final code gave the same 380 verdicts. In the final runs 0 evidence updates of the main engine failed.

**Every method** sees the same passive record, then may run at most 6 experiments within the same cost budget of 40. The menu has one new item, a reference voltmeter. The two previous planners run with their original menu and code. The residual bank and the change detector use a fixed programme and therefore cost more. **Scoring is strict:** a definite statement counts as a confident error unless it is completely true.

### Earlier figures, checked

**Table 6. Earlier figures**

| Earlier figure | Check |
|---|---|
| Greedy 91.6%, witness 89.5% | confirmed from the stored results |
| 53 to 63% confident errors on a scaled voltage sensor | confirmed: 53.3% (witness) and 63.3% (greedy) |
| Compression 90.6% to 75.0% | confirmed. Curvature explains it (5.7) |
| Speed limit broken: 344 against 330 rad/s | confirmed. The encoder read low and the old screen trusted it |
| One pair beat its error bound | explained and corrected (5.5). It was not chance: all four pairs do |

## 7. Results

![Figure 2. World A, 20 motors. Dots are shares, lines 95% bootstrap intervals over motors. The first two panels show the 14 held-out unlisted faults, the third the 12 known faults.](figures/methods.png)

*Figure 2. World A, 20 motors. Dots are shares, lines 95% bootstrap intervals over motors. The first two panels show the 14 held-out unlisted faults, the third the 12 known faults.*

**Table 7. World A, 20 motors**

| Method | Unlisted: confident errors | right component | definite statement | Known: exact | Known: confident errors | Healthy: false alarms | Cost, known |
|---|---|---|---|---|---|---|---|
| **Proposed** | 9.3% [6.4, 12.5] | 57% | 68% | 74% | 0.8% | 0.0% | 15.5 |
| Same claims, greedy planner | 9.6% [7.1, 12.9] | 64% | 74% | 76% | 0.4% | 0.0% | 17.1 |
| Proposed, 10 experiments | 12.1% [8.9, 15.4] | 66% | 80% | 83% | 0.8% | 0.0% | 19.3 |
| Closed library, new menu | 82.5% [78.9, 86.1] | 0% | 82% | 98% | 0.8% | 0.0% | 7.6 |
| Open-set rejection | 33.2% [29.6, 36.8] | 0% | 96% | 91% | 0.8% | 0.0% | 7.6 |
| Previous greedy | 45.0% [41.8, 48.2] | 0% | 97% | 96% | 2.1% | 0.0% | 7.5 |
| Previous witness cuts | 43.6% [40.0, 47.1] | 0% | 94% | 95% | 2.1% | 0.0% | 7.6 |
| Residual bank (fixed programme) | 46.4% [43.6, 48.9] | 0% | 100% | 63% | 27.5% | 0.0% | 35.3 |
| Sparse identification | 49.6% [47.1, 52.5] | 50% | 100% | 55% | 45.4% | 26.2% | 15.5 |

**On faults that are not on the list** the closed library with the new menu made confident errors in 82%. A calibrated misfit threshold (open-set rejection) lowers this to 33%, but can only say “nothing fits”. The proposed method reaches 9.3% and names the right component in 57%. Sparse identification comes close on location (50%), but it is wrong in the other half and raises an alarm on 26% of healthy motors.

**The price is real.** Known faults are diagnosed exactly in 74%, against 96% with the previous greedy method. Confident errors there are 0.8%. The rest is left open or localised. Only 45% of healthy motors get a “no fault found”, about half of those with a list of parts that were not verified. With 10 instead of 6 experiments known faults rise to 83% and healthy ones to 68%, but confident errors on unknown faults rise to 12%: more evidence does not cure a wrong hypothesis class.

**Change detection** with a calibrated threshold raised an alarm in 69% of unknown faults, typically from the first passive record, and in 1.2% of healthy motors. It says that something changed, not what.

![Figure 3. Proposed method, world A, share of motors (%) per held-out family. The last three families are healthy motors, where “right place, nature named” means “no fault found”.](figures/families.png)

*Figure 3. Proposed method, world A, share of motors (%) per held-out family. The last three families are healthy motors, where “right place, nature named” means “no fault found”.*

### Where the errors come from

Two of the 280 held-out episodes were not distinguishable even with the full menu, and one of them caused a confident error. The table counts all 280, criterion P1 the other 278. The errors are not spread evenly:

* **Load-dependent friction: 11 of 26.** Its law depends on torque, and the open friction law depends on speed. The torque looks like a changed load, which is allowed. The heat remains and is blamed on the cooling.
* **Two abnormalities with one named: 5.** The magnet or the cooling is named correctly, the second fault is not mentioned. These statements are true but incomplete, and count as errors.
* **Magnetic saturation: 3.** The simulated motor stalls. Hardly any experiment is then permitted.

Without load-dependent friction the rate would be 5.4% [2.7, 8.5], still not below 5%. This split was made after seeing the results. The same pattern shows in the guarantee: where the dictionary holds a correct law, the true class was wrongly excluded in 3.8% [0.0, 7.5], in line with the 5% of Theorem 1. Where it does not, 32.5% [27.5, 37.5]. **The theorem works inside its assumptions and gives no protection outside them.**

![Figure 4. Risk and coverage in world A, known, healthy and held-out cases together. Each curve sorts the definite statements of one method from most to least confident.](figures/risk_coverage.png)

*Figure 4. Risk and coverage in world A, known, healthy and held-out cases together. Each curve sorts the definite statements of one method from most to least confident.*

### New hypotheses

In 51 cases the right component was declared to follow an unlisted law and the dictionary held a correct one. The method named a law in 48, and all 48 were right: voltage sensor offset (20) and gain (13), and curvature of the current sensor (15). Where no correct law exists, it named one anyway in 1 of 66, and otherwise stopped at the component. Each named law comes with a unit, a size with uncertainty and predictions for experiments not yet run.

### Preregistered criteria

**Table 8. Preregistered criteria**

|  | Criterion | Result |  |
|---|---|---|---|
| P1 | Confident errors on distinguishable held-out faults below 5% | 9.0% [5.8, 12.3] | **missed** |
| P2 | Known faults exactly diagnosed: 90% or more | 73.8% [70.4, 77.1] | **missed** |
| P3 | Healthy false alarms below 5% | 0 of 80 | met |
| P4 | Definite statement on at least half of the held-out faults | 67.9% [63.6, 71.4] | met |
| P5 | Right component more often than every rival | smallest lead +6.8 points [+1.8, +11.1] | met |
| P6 | An existing law is named correctly in at least 80% | 48 of 51 | met |
| P7 | Cost at most 20% above the previous greedy planner | 2.07 times the cost | **missed** |
| P8 | No true peak outside the envelope | 31 episodes outside | **missed** |
| P9 | True class wrongly excluded in at most 5% | 24.3% [21.1, 28.2] | **missed** |
| P10 | As P1, in world B | 13.0% [8.0, 18.0] | **missed** |
| P11 | Bounded memory gives the same verdict in 90% | 62.4% [59.7, 65.0] | **missed** |

**P8 needs an explanation, not an excuse.** In all 31 episodes the winding was already above 70 °C before the first experiment. In 29 of them the simulated magnetic saturation had stalled the motor under normal duty, in 2 it was high friction with a heavier load. No experiment moved a motor from inside the envelope to outside it, and the peak rose by at most 2.7 °C afterwards. But the screen still allowed experiments on an overheated motor, which is wrong. It needs a stop rule.

P2, P7 and P11 were expected to fail, and the protocol said so before the runs. P1, P8, P9 and P10 were not.

## 8. Ablations, world B and healthy changes

**Claim gate.** Without it (posterior probability alone, 8 motors) confident errors on held-out faults were 8.0% instead of 5.4%. Paired difference: −2.7 points [−5.4, −0.9]. It costs 4.5 points of coverage. So the gate helps, but the larger step comes from having open laws at all.

**Planner.** Against greedy information with the same claim rule, my planner changed confident errors by −0.4 points [−2.9, +2.1], right component by −6.4 points [−11.1, −1.8] and cost by −1.3 units. It was better only for healthy motors (45% against 29% cleared). For finding faults, use the greedy planner.

**Voltmeter.** Without it, definite statements on held-out faults fell from 61% to 55%, and errors did not change. The blind-spot theorem is right, but here the torque balance under a known load can often replace the voltmeter.

**Table 9. Different physics**

| World B, 10 motors | Unlisted: confident errors | right component | Known: exact | Known: confident errors |
|---|---|---|---|---|
| **Proposed** | 12.9% [8.6, 17.9] | 49% | 41% | 10.0% [5.0, 15.0] |
| Closed library, new menu | 78.6% [73.6, 83.6] | 0% | 85% | 8.3% [4.2, 13.3] |
| Open-set rejection | 28.6% [24.3, 32.9] | 0% | 68% | 4.2% [0.8, 7.5] |
| Previous greedy | 44.3% [39.3, 49.3] | 0% | 82% | 6.7% [3.3, 10.0] |
| Sparse identification | 51.4% [47.9, 55.0] | 49% | 38% | 62.5% [51.7, 75.0] |

In world B confident errors on **known** faults rise to 10%, which is worse than the previous greedy method (7%). Friction or magnet faults are combined with an invented cooling fault. The likely reason is the third thermal node: the simple model reads the different heat path as a change of the cooling. I did not test this separately. **An open hypothesis can also absorb model error.** This is the main argument against trusting the method on a real motor today.

**Healthy but different motors** (weak supply, pump-like load, new brushes): no false alarm in 60 episodes in world A and 30 in world B. Statements were given for 45% and 20%.

## 9. Bounded memory, speed and safety

**Bounded memory.** The compact version keeps seven matrices, one per noise model, in 19,684 bytes (single precision; computed here in double). It gave the same verdict in only 62.4% [59.7, 65.0] and the same leading explanation in 81%. Confident errors on held-out faults rose from 9% to 16%. The algebra is exact. The loss comes from linearising each experiment at the estimate of that moment. The median change of the evidence is 1.9, but one case in ten changes by more than 319, which decides verdicts. 4 of 760 runs gave no finite result. **Do not use the compact form for final verdicts.** Keep the raw records of an investigation, which are at most seven.

**Software cost.** One investigation takes about 2.1 s of computing on one core for known and 4.5 s for unknown faults. The previous greedy planner needs 0.19 s. Adding one experiment to the compact memory takes about 10 ms. These are Python timings with four processes running, not hardware claims. An investigation of a known fault takes 4.5 experiments, 3.1 minutes and 2.2 kJ on average, against 2.3, 1.1 and 1.1 with the previous greedy planner.

**The earlier speed violation** (344 rad/s against 330) happened because the encoder read low and the screen trusted it. The new screen takes the larger of two bounds, from the encoder and from the back-EMF, and holds if at most one route is faulty. The highest true speed in 1140 episodes was 313 rad/s. The winding temperature uses the comparison theorem for cooperative heat models with the two-node model. World B has three nodes, so there the bound is not proven.

## 10. What is new and what is not

I searched for each building block on 26 December 2026. For most sources I read the abstract or an excerpt, not the whole paper. “Not found” is therefore weak evidence. The full matrix is in `docs/NOVELTY_MATRIX.md`.

**Table 10. Novelty, short version**

| Element | Closest precedent | Status |
|---|---|---|
| Component with an “unknown” mode | consistency-based diagnosis and behavioural modes [1, 2] | adapted |
| Locating unknown faults from residuals | one-class and neural residual methods [3, 4] | adapted |
| Locating and naming missing physics with a test | LISDD, June 2026 [5]. It locates an operating regime in given data. Here a component is located with chosen experiments | closest recent precedent |
| Sparse terms from a dictionary | SINDy-type discrepancy models [6, 7] | known, used as a rival |
| Mixture e-value, stopping at any time | universal inference and safe testing [8, 9, 10] | known |
| Projection tests break under a planner | reduced-filtration tests [10, 11] | principle known; I did not find the warning for active diagnosis |
| Experiments that separate models | separating inputs, track-and-stop [12, 13, 14] | adapted |
| Zero value of an experiment nobody on the list disputes | design under misspecification [15, 16] | elementary, possibly not stated this way |

**My reading:** no single ingredient is new. The combination may be: name a component only after all others are cleared by valid sequential tests, against unknown laws, with a planner that aims at the evidence still missing. A specialist should check this before anyone claims it.

## 11. Use in NeuroCore, safety and integration

Useful for the products, in this order: the **claim gate** (it only withholds statements), the **open law slots with the voltmeter**, and the **two-witness speed bound** (it can only remove proposals). The planner is optional. NeuroCore itself suits an always-on trigger that a new passive record is worth taking. The matrix updates, the non-linear fit and the planner run in ordinary floating point, and I found no advantage of spikes for them. There are no hardware measurements, so there is no claim about silicon.

Every experiment is a proposal for a person. No code here can start a motor. NeuroSafe and SafetyGate were not touched. An independent overspeed and overtemperature trip must keep authority, because the certificate assumes that at most one of the two speed routes is faulty.

## 12. The smallest physical experiment that could prove this wrong

* **Setup.** One small d.c. motor with encoder, current and voltage sensing and a housing thermistor, a calibrated reference voltmeter, a coupling that can be opened, and a hand-set supply limit. A person approves and starts every run.
* **Faults.** Commission twice, then blind-draw 20 runs: 5 healthy, 5 with a resistor in the phase lead (known cause), 5 with a divider that scales the voltage reading by 5 to 9% (unknown to the operator, not on the list), 5 with extra friction from a felt brake.
* **Prediction.** The previous diagnosis names a wrong listed cause in most divider runs. The proposed one asks for a measurement that involves the true voltage or a known torque, then names the voltage sensor or stays open.
* **It is refuted** if it makes three or more confident errors in the 20 runs, if it blames a component in two or more healthy runs, or if it leaves more than half of the divider runs open.
* **Cost.** About a day of bench time. At a true error rate of 5%, three or more errors in 20 happen by chance in 7.5% of campaigns. So this experiment can refute the claim, but it cannot confirm the 5% target.

## 13. Limits

* Simulation only, with two simulators that I wrote myself. World B has different friction, heat, brush and iron physics, but it is still a d.c. motor.
* The guarantee is an average over an assumed prior of unknown laws, for one unknown mechanism. Two unknown mechanisms at once are outside it.
* The non-linear evidence is approximate. A wrong linear screen once discarded the right answer during development. It was repaired and is documented as counterexample C7.
* One motor type, one fault onset. Faults do not grow during the investigation.
* The healthy scatter of the laws (2% of a material fault for sensors, 5% for physical laws) was set on development motors. It decides how small a fault can be told from normal ageing.
* Costs of experiments are declared, not measured.

## 14. Files and reproduction

```
python -m pip install -r requirements.txt
python -m pytest -q tests
python verify/theorems.py
python verify/geometry.py
python experiments/run.py --seeds 7001:7001 --methods falsify,closed --output results/check/one.json
python experiments/compare.py results/check/one.json results/full/a_7001.json
```

The same commands work in PowerShell. The protocol is in `configs/preregistered.json`. It was committed before the final runs. All raw verdicts are in `results/full/`.

## Sources

1. Survey text on model-based diagnosis with unknown and behavioural modes (Struss, handbook chapter). <https://www.cse.sc.edu/~mgv/csce781sp13/presentations/struss-handbook-chapter.pdf>
2. Model-based diagnosis lecture, “suspending constraints” for novel faults. <https://web.mit.edu/16.410/www/lectures_fall04/L21_model-based_diagnosis.pdf>
3. Jung, isolation and localization of unknown faults using neural network-based residuals. <https://arxiv.org/pdf/1910.05626>
4. Lundgren and Jung, open-set classification of time-series data. <https://arxiv.org/pdf/2009.04756>
5. Where is my physics wrong? Localized and identifiable discovery of model discrepancy (LISDD). <https://arxiv.org/pdf/2606.23215>
6. Ebers, Steele and Kutz, discrepancy modeling framework. <https://arxiv.org/pdf/2203.05164>
7. Rapid Bayesian identification of sparse nonlinear dynamics (Bayesian-SINDy). <https://arxiv.org/html/2402.15357v2>
8. Wasserman, Ramdas and Balakrishnan, universal inference. <https://arxiv.org/pdf/1912.11436>
9. Ramdas, Grünwald, Vovk and Shafer, game-theoretic statistics and safe anytime-valid inference. <https://arxiv.org/pdf/2210.01948>
10. Combining evidence across filtrations. <https://arxiv.org/pdf/2402.09698>
11. Pérez-Ortiz et al., E-statistics, group invariance and anytime-valid testing. <https://arxiv.org/pdf/2208.07610>
12. Design of active inputs for set-based fault diagnosis. <https://ieeexplore.ieee.org/document/6580382>
13. Garivier and Kaufmann, optimal best arm identification with fixed confidence. <https://arxiv.org/pdf/1602.04589>
14. Kaufmann, Cappé and Garivier, complexity of best-arm identification. <https://arxiv.org/pdf/1407.4443>
15. Robust Bayesian active learning under misspecification. <https://arxiv.org/pdf/2506.07805>
16. Active learning of model discrepancy with Bayesian experimental design. <https://arxiv.org/pdf/2502.05372>
17. Bendale and Boult, towards open set deep networks (OpenMax). <https://ar5iv.labs.arxiv.org/html/1511.06233>
18. Frisk and Krysander, fault diagnosis toolbox tutorial: structural isolability, electric motor example. <https://faultdiagnosistoolbox.github.io/assets/pdfs/safe15_tutorial_4.pdf>
19. Adaptive auditing of AI systems with anytime-valid guarantees. <https://arxiv.org/pdf/2605.07002>
