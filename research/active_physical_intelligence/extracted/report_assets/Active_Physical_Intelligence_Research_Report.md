# Asking the right question: active diagnosis with witness cuts

Master Research Mission 04. Mathematical discovery of information-seeking industrial systems. 26 December 2026. Simulation evidence only.

> **Decision.** Let the diagnosis ask for experiments: exact causes rose from 5% without experiments to about 90%. But choose the next experiment with the simpler greedy information rule. It was slightly better (92%), at the same cost. Keep my witness method for the job that greedy cannot do: showing when an ambiguity cannot be settled with the permitted experiments, and naming what is missing.

## 1. Executive summary

**The question.** When a motor’s signals fit several explanations, more computing does not help. Can a system notice this, work out which safe experiment would settle it, and admit when none would?

**The idea.** For two competing explanations, find the pair of machine states, one per explanation, that a proposed set of experiments would tell apart worst. I call this pair the witness. Each witness gives one linear inequality on the plan. Collecting them gives the cheapest plan that is sufficient. A witness that survives every permitted experiment proves, within the model, that this ambiguity stays open.

**What held up in simulation.**

* On 40 fresh motors and 16 scenarios, asking for 2.2 experiments on average named the exact causes in 89.5% of cases. A fixed test programme that stops early reached 66.2% at 2.5 times the cost. Classical D-optimal design reached 66.6%.
* Confident wrong statements: 0.5%. False alarms on healthy motors: 0.0%.
* Some ambiguities cannot be resolved by any speed profile. An encoder scale error on a loaded motor is identical to a weaker magnet with changed friction, inertia and load. This is proven, and an independent reference is the only way out.
* When a diagnosis stayed open with the coupled motor alone, allowing the reference instruments resolved 90% of the 71 cases.
* A warning that normal duty itself overheats the motor caught 83 of 83 such cases.

**What failed.**

* **My planner did not beat a simple rival.** Against greedy information the difference in exact causes was −2.0 [−4.1, −0.2] points. Planning ahead also brought no gain where theory suggested it would, after the friction reference is lost.
* **A constant that I assumed ruined two machines in round 1.** The magnet’s temperature coefficient was taken from a table. Every policy then diagnosed faults that did not exist. Measuring it at commissioning cut confident errors from 4.2% to 0.5%.
* **A fault that is not on the list is often misnamed.** With a voltage-sensor fault, 53% of the verdicts were confident and wrong.
* **The safety screen trusted the encoder too much.** With an encoder that reads low, the true speed went above the 330 rad/s limit in some proposals. A corrected screen that always assumes an encoder error removed this in a repeat test (section 11).

**Recommendation.** Run the laboratory protocol of section 13 before any product work. Start with the falsification test of section 16.

## 2. Terms

**Table 1. Terms used in this report**

| Term | Meaning |
|---|---|
| Passive record | 15 minutes of normal operation at two speeds, without any special test |
| Nuisance | an unknown that matters for the signals but is not a fault, such as load or a warm room |
| Anchor | a quantity known from commissioning or from an independent instrument |
| Separation D | how far apart two explanations are after the experiments, in squared standard deviations, when every nuisance helps to confuse them |
| Witness | the pair of machine states that attains the separation D |
| Exact causes | the verdict names exactly the true set of faults with at least 95% probability |
| Open | more than one explanation is left. This is an honest result and not an error. |

## 3. Prior work and what is new

I could read most prior work only as abstracts and search extracts. A full literature review is needed before any claim of novelty is published.

**Table 2. Prior work**

| Known method | Relation to this work |
|---|---|
| Active fault diagnosis with separating inputs [1, 2, 3] | Same goal. These works design inputs that keep the outputs of rival models apart for bounded or uncertain disturbances, often through bilevel or integer programming. |
| T-optimal design for model discrimination, solved as a semi-infinite programme [4, 5, 6] | Closest mathematical relative. The rival model is refitted in the worst way, and constraints are added one at a time. My planner uses the same exchange idea. |
| Bhattacharyya bound for input design [7] | The upper error bound used here is standard. |
| Most confusing alternatives in bandit theory [8, 9] | Same role as the witness, for lower bounds on the number of samples. |
| Bayesian active learning, EC² [10] | Shows that greedy information can fail with noisy tests and offers a remedy. Greedy information is my strongest rival. |
| Structural identifiability and symmetries [11, 12] | The gauge theorem is a scaling symmetry of the kind known there. |
| Rank deficiency in machine models; coast-down and no-load tests [13, 14] | The physical experiments are established practice. |

**What I consider new, stated narrowly:** joining nuisance-aware worst pairs, additive cost constraints over a menu of whole experiments, and a certificate that covers adaptive policies, in one procedure for physical diagnosis. I found no source with this combination. The gauge theorem for a full electro-thermal motor with three unknown sensor gains is a small application result. The previous mission’s set-based learning and the separate work on certified memory are not used here.

## 4. Physical foundation

### 4.1 State-space model

The machine is a brushed permanent-magnet DC motor with a speed loop. The simulator integrates these four states every 2 ms:

$$L\,\dot i = v - R(T_w)\,i - K(T_h)\,\omega ,\qquad (J+J_L)\,\dot\omega = K(T_h)\,i - \tau_c - b\,\omega - \tau(\omega)$$

$$C_w\dot T_w = R(T_w)\,i^2 - G_{wh}(T_w-T_h) ,\qquad C_h\dot T_h = G_{wh}(T_w-T_h) + \eta(\tau_c+b\omega)\omega - G_{ha}(T_h-T_a-e)$$

$$R(T_w)=R_{25}\,[1+\alpha(T_w-25)] ,\qquad K(T_h)=K_{25}\,[1-k_b(T_h-25)] ,\qquad \tau(\omega)=\tau_0\,[1+\kappa(\omega/\omega_0-1)]$$

Here e is the difference between the air at the motor and the room thermometer, and the load has an unknown size and an unknown dependence on speed. The sensors report

$$i_m=(1+g_i)\,i+o_i ,\qquad \omega_m=(1+g_\omega)\,\omega ,\qquad T_m=T_h+b_T ,\qquad V_m\approx V$$

I wrote these equations from first principles and did not take any from P11. Inductive voltage is present, copper resistance follows winding temperature, cooling acts on temperature and not on the load current, and friction heat enters the housing.

**Table 3. Simulated motor (24 V class, about 15 W). Values are plausible, not measured.**

| Quantity | Typical value | Spread between machines |
|---|---|---|
| R at 25 °C, L | 0.9 Ω, 0.9 mH | 10%, 10% |
| K | 0.052 V s/rad | 8% |
| Motor inertia J, coupled load inertia | 2×10<sup>-4</sup> kg m² each | 15%, 20% |
| Coulomb and viscous friction | 0.008 N m, 2.5×10<sup>-5</sup> N m s/rad | 20%, 20% |
| Load at duty speed | 0.03 to 0.11 N m | unknown to the diagnosis |
| Winding-to-housing and housing-to-air conductance | 0.83 W/K, 0.33 W/K | 15%, 12% |
| Heat capacity of winding and housing | 40 J/K, 180 J/K | 15%, 15% |
| Duty speed | 210 to 280 rad/s | uniform |

### 4.2 What was verified

* **Dimensions.** Every voltage, torque and heat term agrees, checked with exponents of the base units.
* **Energy.** Supplied power equals the change of stored energy plus heat to air, shaft power and the part of friction heat that misses the housing. The identity closes symbolically, and the simulator closes it to 0.2% in a test.
* **Direction of effects.** Halving the cooling conductance raises the housing temperature and leaves the load current unchanged. More inductance slows the current.

### 4.3 Two different models

The diagnosis uses a simpler model with 18 unknowns: quasi-steady current, bin averages and two thermal nodes. The simulator adds effects that the diagnosis does not know: Stribeck friction, grease that thins with heat, convection that grows with temperature, load ripple and wander, current ripple heating, controller transients and correlated sensor noise. Agreement is therefore not built in. The first version of this model had 17 unknowns and took the magnet’s temperature coefficient k<sub>b</sub> from a textbook. That was the most expensive mistake of the study (section 9).

## 5. What can and cannot be told apart

These results hold for noise-free signals and any input. No algorithm can get around them. Only a different kind of evidence can. They were checked symbolically, and separately with exact integer arithmetic on Taylor expansions of the full model.

### 5.1 Unknown sensor scales act like a change of units

**Theorem 1.** Suppose the voltage, current and speed readings carry unknown factors λ<sub>v</sub>, λ<sub>i</sub>, λ<sub>ω</sub>. Every trajectory of the readings is also produced, with perfect sensors, by the machine

$$R'=R\frac{\lambda_v}{\lambda_i},\;\; L'=L\frac{\lambda_v}{\lambda_i},\;\; K'=K\frac{\lambda_v}{\lambda_\omega},\;\; (J,b)'=(J,b)\frac{\lambda_v\lambda_i}{\lambda_\omega^2},\;\; (\tau_c,\tau)'=(\tau_c,\tau)\frac{\lambda_v\lambda_i}{\lambda_\omega},\;\; (G,C)'=(G,C)\lambda_v\lambda_i$$

*Proof.* Substitute. Each equation is multiplied by one common factor (λ<sub>v</sub>, λ<sub>v</sub>λ<sub>i</sub>/λ<sub>ω</sub>, or λ<sub>v</sub>λ<sub>i</sub>), so its zero set does not change. ■

**Consequences.** Three unknown gains need three independent references. An encoder that reads 6% high looks exactly like a weaker magnet, a smaller inertia, less friction and a changed load. No speed profile can break this. It takes a quantity the gauge would have to change but which is known: a tachometer, a trusted inertia on an uncoupled motor, a trusted friction value, or a known added torque.

### 5.2 Friction or load

**Theorem 2.** On a coupled shaft, moving any torque d(ω) from load to friction leaves current, voltage and speed unchanged. The only trace is heat η d(ω) ω in the housing, and an equal unknown heat source cancels it. *Proof.* Only the sum of the two torques enters the mechanical equation, and only friction enters the heat balance. ■

So friction and load can be separated thermally only as well as the heat balance is trusted. Uncoupling the shaft removes the ambiguity.

### 5.3 Warm surroundings or thermistor

**Theorem 3.** Air that is c degrees warmer than the room thermometer says, and a thermistor that reads c degrees too high, give the same readings at every load and speed after a matching small change of R<sub>25</sub>, α and the corresponding magnet constants. If R<sub>25</sub> and α are trusted, the voltage under current contains the difference, but only a few tenths of a percent per degree. Section 10 shows that this is too little in practice. An independent thermometer settles it.

### 5.4 Healthy ageing or degradation

**Theorem 4.** If ageing and degradation change the same parameter by the same amount, they have the same law for every experiment, so the error of any decision between them is at least one half in the worst case. Physics cannot draw this line. The owner must declare an allowed change. This study uses 1% for magnets, 2% for resistance, 8% for friction and 5% for cooling (one standard deviation).

### 5.5 Resistance fault or hot copper

With one operating point, a higher R<sub>25</sub> and a hotter winding give the same voltage. The temperature part returns to zero after a long rest and the fault does not. A short locked-rotor test on a cold motor therefore separates them. The remaining risk is the thermistor, because it is what says that the motor is cold.

### 5.6 Exact rank results

**Table 4. Can all listed unknowns be found locally? (exact rank of the output map)**

| Experiments, noise-free | Magnet or encoder, motor inertia trusted | Magnet or encoder, inertia unknown | All constants, sensors trusted |
|---|---|---|---|
| Loaded running and loaded coast-down, any speed profile | no | no | no |
| Idle running with speed changes | yes | no | yes |
| Idle coast-down | yes | no | no |
| Idle running and idle coast-down | yes | no | yes |
| The same with a tachometer | yes | yes | yes |
| Loaded running with a tachometer | yes | no | no |

In the coupled case the motor inertia is never identifiable, since only the sum with the load inertia matters. The test is exact arithmetic at random parameter values. A “yes” is a proof for almost all parameters, and a “no” is correct with overwhelming probability. A tachometer row assumes a perfect instrument.

### 5.7 Full rank is not uniqueness

**Counterexample.** Take the thermal network with known winding capacity C<sub>w</sub>. Its response from winding heat to housing temperature depends on three numbers and has three unknowns. The Jacobian is regular, so Fisher information has full rank. Yet there is a second exact solution:

$$G_{wh}'=\frac{C_w G_{ha}}{C_h} ,\qquad C_h' = \frac{C_w G_{ha}}{G_{wh}}$$

For the values used here the pairs (0.833 W/K, 180 J/K) and (0.074 W/K, 16 J/K) fit equally well for every input. Only prior knowledge of the size of the motor excludes the second one. Rank says nothing about this. It also says nothing about precision: from the passive record alone, more than half of the 18 directions carry almost no information (section 10).

### 5.8 Other methods the mission asked for

**Table 5. Methods considered**

| Method | Use and result |
|---|---|
| Nonlinear observability | Section 5.6 is an observability rank test: unknown constants are treated as states that do not change, and the output is differentiated in time. |
| Persistent excitation | One steady speed gives one torque, one voltage and one heat equation, so size and slope of friction or load cannot both be found. The passive record therefore uses two speeds. More excitation adds precision but cannot break the gauge of theorem 1. |
| Reachability | Every speed step on the menu lies within the 4.5 A drive limit. The slow state is the winding temperature. The screen of section 7 bounds it by simulation at pessimistic corners and not by a formal reachable set. |
| Optimal control | Not pursued. The menu holds whole experiments with fixed shapes, because people can check and approve those. An optimised waveform might be more efficient. |
| Minimax or Bayes | Both. Causes and their probabilities are Bayesian, nuisances are treated by the worst case inside their uncertainty. |

## 6. The mechanism: witness cuts

### 6.1 Idea

Suppose the magnet and the encoder are both still possible. Before proposing an experiment, let the wrong explanation defend itself: find the pair of parameter sets, one per explanation, that would make all proposed results look as similar as possible. This pair is the **witness**. If even the witness is separated, the plan is good. If not, the witness says exactly what is missing. If the witness survives the whole menu, the ambiguity cannot be settled safely with the experiments available, and the system says so.

### 6.2 Hypotheses and belief

There are 13 fault modes: resistance, magnet, friction, cooling, warm surroundings, and both signs of current offset, current gain, encoder scale and thermistor bias. With no mode, one mode or two modes active, this gives 88 hypotheses. Hypothesis a is a Gaussian prior on the 18 unknowns: the commissioned value with its covariance, the declared healthy change, and a shifted, widened prior for each active fault. Load size and load slope are free in all of them. Evidence is Laplace’s approximation. Warm surroundings are a harmless cause, so they count as healthy.

### 6.3 Separation

Let hypothesis a have current estimate m<sub>a</sub> and covariance P<sub>a</sub>. Experiment u gives y = h<sub>u</sub>(θ) + noise with covariance N<sub>u</sub>. N<sub>u</sub> includes slow correlated noise, constant model error, and the unknown start temperatures of that experiment. A plan n says how often each experiment is run. Its separation is

$$D_{ab}(n)=\min_{p,q}\; 2\,p^T P_a^{-1}p + 2\,q^T P_b^{-1}q + \sum_u n_u \,\| h_u(m_a+p)-h_u(m_b+q)\|^2_{N_u^{-1}}$$

**Theorem 5 (what separation buys).** For linear h and Gaussian noise, D<sub>ab</sub> is the squared Mahalanobis distance between the two predictive distributions with their averaged covariance. For a plan fixed in advance, the Bayes error between a and b is at most

$$P_{err}\;\leq\;\sqrt{\pi_a\pi_b}\;\exp(-D_{ab}(n)/8)$$

*Proof.* Eliminating p and q from the quadratic gives the averaged covariance. The bound is Bhattacharyya’s. Its exponent is D/8 plus a log-determinant term that is never negative. ■

### 6.4 Each witness is one linear inequality

For a fixed witness z = (p, q), the sum above is linear in n:

$$D_{ab}(n)\;\leq\;\mathrm{price}(z)+\sum_u n_u\,s_u(z) ,\qquad s_u(z)=\|h_u(m_a+p)-h_u(m_b+q)\|^2_{N_u^{-1}}\geq 0$$

So every plan that reaches the target d must satisfy Σ n<sub>u</sub> s<sub>u</sub>(z) ≥ d − price(z). That is one covering constraint per witness.

```
repeat
    n  <- cheapest integer plan that satisfies all constraints so far     (lower bound)
    for every pair (a, b): z <- worst witness of n                        (closed form)
        if separation < target: add the constraint of z
until no pair is violated
```

**Theorem 6 (exactness).** With a finite menu and a limit on repeats, the loop stops after finitely many rounds. It returns a cheapest adequate plan of the linear model, or shows that none exists. *Proof.* No adequate plan is ever cut off, by the inequality above, so the covering cost is a lower bound. The current plan violates its new constraint, so no plan is visited twice, and there are finitely many. At the end the plan is adequate and its cost equals the lower bound. ■

### 6.5 Certificate of impossibility

**Theorem 7.** Let θ<sub>a</sub> and θ<sub>b</sub> be two states that belong to different causes, and let S = Σ n<sub>u</sub> s<sub>u</sub> over the whole allowed menu with all repeats. Every policy, adaptive or not, that stays within this menu and then decides has, for at least one of the two states, an error of at least

$$\Phi(-\sqrt{S}/2)$$

*Proof.* Whatever an adaptive policy sees is a function of the results of the complete menu. A decision based on part of the data cannot beat the best test on all of it. For two Gaussian laws with equal covariance, the average error of that test is Φ(−√S/2). ■

**Conditions.** Noise is Gaussian with the stated covariance, and an experiment’s law does not depend on what was run before. The second condition is only approximately true for a motor that warms up. The code evaluates S with the non-linear model at an explicit pair of states. The linear value alone was not reliable: in development it once gave S = 1.5 where the true value was 31.5, so I replaced it.

The program reports a pair as **blocked** if a forbidden or unavailable experiment would settle it, and as **impossible** if nothing on the menu would.

### 6.6 Why one-step planning can fail

**Counterexample.** Let y<sub>1</sub> = fault + x and y<sub>2</sub> = x, each with small noise, where x is an unknown friction. Alone, y<sub>1</sub> says nothing, since x can hide the fault, and y<sub>2</sub> does not even contain the fault. Together they decide. Separation is therefore not submodular, and a planner that scores one experiment at a time sees two useless options. That greedy information can fail in this way is known in general [10]. Section 10 shows that a real pair of motor tests behaves like this.

### 6.7 From plan to proposal

After each result the belief is updated and the plan is made again. The implemented target asks for enough expected evidence to confirm the leading explanation against each rival:

$$d_{ab}=2\rho\,\ln\!\left(\frac{0.95}{0.05}\,m\,\frac{\pi_b}{\pi_a}\right),\qquad \rho=1.5$$

with m the number of rivals. This is cheaper than the symmetric guarantee of theorem 5, which I kept as an ablation. From the plan, the experiment with the most progress per cost goes first. Diagnosis stops when one set of causes has 95% probability, when the budget of 40 points or six experiments is used, or when no allowed plan is useful. If the data do not fit any hypothesis, the verdict is “unexplained”.

### 6.8 Formal objective

The mission asks for a balance between seven concerns. I kept them apart, because one weighted sum would hide safety behind convenience:

**Table 6. The parts of the objective**

| Concern | Where it enters |
|---|---|
| Worst-case separation | constraint D<sub>ab</sub> ≥ d<sub>ab</sub> for each relevant pair |
| Remaining uncertainty and prior probability | target d<sub>ab</sub> |
| Expected information gain | order of the experiments within the plan |
| Duration, energy, disruption | cost: 1 point per minute, 1 per 5 kJ, plus handling points |
| Physical safety | hard filter before planning. It is never traded against information. |

The handling points are placeholders. The ranking of policies can change with other costs, so an owner must set them.

## 7. Interventions and safety

**Table 7. The menu of 20 experiments**

| Experiment | Handling points | What it adds |
|---|---|---|
| Watch 1 or 10 min | 0 | averages noise, thermal trend |
| Speed −15%, +10%; dither ±5%, ±15% | 0.5 to 2 | slope of friction and load, inertia |
| Known extra load 0.02 N m | 3 | an absolute torque |
| Loaded coast-down, 0.6 s | 2 | back-EMF against encoder, total drag |
| Idle at one or two speeds; idle coast-down | 4 | friction without load; motor inertia as reference |
| Standstill zero | 2 | current offset |
| Rest 10 min | 4 | thermal time constant |
| Locked rotor 1.5 A, cold or warm | 6 to 8 | resistance at zero speed |
| Reference tachometer, thermometer, current clamp, air temperature at motor | 2 to 5 | breaks a sensor ambiguity directly |

**Envelope.** Winding 70 °C, current 5 A, speed 330 rad/s, voltage 23 V. An experiment is offered only if every surviving explanation, with each unknown pushed 2.5 standard deviations in the harmful direction, stays inside. If normal duty itself might exceed a limit under that rule, an experiment may at most reach what duty does. This is a conservative screen based on a model. It is not a proof of safety.

**Overheating warning.** Before any experiment, the system predicts two hours of normal duty for every explanation with at least 5% probability. If one of them exceeds the winding limit, the advice is to reduce duty first. This came out of round 1.

**Authority.** The output is a `Proposal`, a data record whose field `authorised` is always false. Setting it to true raises an error. In the simulation, a stand-in plays the person who approves. No NeuroSafe or SafetyGate code was read into, changed by or called from this project.

## 8. Experiment design

**Episode.** A motor is drawn at random and commissioned while healthy with 15 experiments and reference instruments. Later the same motor returns on another day, with healthy drift, an unknown load, and perhaps faults. All policies receive the same 15-minute passive record at two speeds. Then each may propose up to six experiments. Belief, stopping rule, noise model and safety screen are the same code for all. Only the choice of the next experiment differs.

**Scenarios.** Four healthy cases (normal, new load, warm surroundings, aged to the edge of the allowed range), eight single faults, and four hard ones: friction with a new load, resistance with thermistor, friction with current offset, magnet with cooling. Fault sizes include +18 to 34% resistance, −7 to −13% magnet, +50 to 120% friction, −28 to −50% cooling, 4 to 8.5% encoder and 4 to 8 K thermistor.

**Table 8. Policies**

| Policy | Rule |
|---|---|
| A. Passive anchored | No experiment. Compares with the commissioned reference and keeps every explanation that fits. Same principle as the earlier anchored diagnosis, re-implemented here. |
| B, B2. Fixed programme | Six declared experiments in fixed order. B always runs all of them, B2 stops when the verdict is clear. |
| C, C2. Simple heuristics | Shake the machine harder, in order of size; or cheapest experiment first. |
| D. D-optimal | Largest gain in the determinant of the full information matrix per cost. |
| D2. Greedy information | Largest expected information about the cause per cost, one step ahead. A strong modern rival that I added. |
| E. Witness cuts | The proposal. |

**Rules fixed in advance.** Criteria, seeds and the rejection rule were committed before the held-out runs. I also wrote down that I expected a tie with greedy information. Scores count an episode as solved only when the exact set of causes is named with 95% probability. Intervals are 95% bootstrap intervals over machines.

## 9. Round 1: a hidden assumption made healthy machines look broken

Round 1 ran on 40 new machines. The witness planner named the exact causes in 87.2% of 640 episodes, greedy information in 89.2%. Two machines, 3036 and 3039, stood out: most of their verdicts were wrong for every policy, often a current offset that did not exist.

**My first explanation was wrong.** I suspected bad commissioning and gave the system the true constants. The errors stayed. The real cause was a number that I had not treated as unknown: the magnet’s temperature coefficient k<sub>b</sub>. The model used the nominal value, while real units differ by about 15%, and these two were 26% below and 34% above it. When the motor returned at another temperature, back-EMF did not fit, and the inference explained the gap with a fault.

Setting only this coefficient of the simulated motor to nominal removed all wrong verdicts on the four machines I tried. The coefficient is identifiable from the commissioning data that already existed. So version 2 treats it as the 18th unknown. It is recovered to about 3%.

**Lesson.** More experiments do not help against a wrong constant. Every policy asked reasonable questions and misread the answers with confidence. For real motors, the list of quantities that are assumed rather than measured deserves more attention than the planner.

Round 1 also broke the winding limit on three machines with heavy friction and a high load. Their normal duty alone would have heated the winding to 88–96 °C. The right advice there is to reduce duty, and round 1 had no way to say it. Version 2 has a warning.

**Table 9. Round 1 against the criteria. These results stay on record.**

| Criterion | Round 1 | Observed |
|---|---|---|
| C1 | pass | solved +24.1 [+21.2, +26.7] points; cost ratio 0.42 |
| C2 | pass | errors 4.2%; false alarms on healthy 1.2% |
| C3 | **fail** | solved −2.0 [−3.6, −0.5] points; cost +0.1 [−0.2, +0.4] |
| C4 | **fail** | solved −3.8 [−8.8, +1.2] points; cost −1.2 [−2.1, −0.3] |
| C5 | pass | solved +21.2 [+17.7, +25.0] points; cost −2.7 [−3.2, −2.2] |
| C6 | pass | solved +82.8 [+78.1, +86.7] points |
| C7 | **fail** | 187 pairs; corrected p: inference model 0.01, full simulator 0.053 |
| C8 | pass | errors 6.7% |
| C9 | **fail** | confident wrong statements 63.3% |
| C10 | **fail** | largest true values 74.8 °C, 4.50 A, 340 rad/s |
| C11 | pass | 334 ms per decision |

The descriptive suites of round 1 that had no criterion were stopped or not started once the defect was known. For round 2, I fixed the seeds and criteria again before any run. I changed the model constant and the warning, and nothing else.

## 10. Round 2: results on 40 further machines

### 10.1 All experiments available

**Table 10. Main suite, 640 episodes per policy**

| Policy | Exact causes | Left open | No fit | Wrong, missed or false alarm | Cost, points | Experi-ments | Minutes | Energy, kJ |
|---|---|---|---|---|---|---|---|---|
| A. Passive anchored | 5.5% | 94.5% | 0.0% | 0.0% | 0.0 | 0.0 | 0.0 | 0.0 |
| B. Fixed programme | 61.7% | 35.2% | 3.1% | 0.0% | 35.4 | 5.9 | 11.6 | 11.3 |
| B2. Fixed, stops early | 66.2% | 33.0% | 0.8% | 0.0% | 18.4 | 3.5 | 5.4 | 4.3 |
| C. Heuristic excitation | 43.3% | 55.5% | 0.5% | 0.8% | 16.3 | 4.2 | 7.1 | 8.4 |
| C2. Cheapest first | 30.8% | 68.9% | 0.0% | 0.3% | 9.2 | 4.8 | 2.8 | 2.7 |
| D. Classical D-optimal | 66.6% | 30.2% | 2.5% | 0.8% | 10.4 | 3.7 | 1.3 | 1.1 |
| D2. Greedy information | 91.6% | 5.6% | 2.2% | 0.6% | 7.6 | 2.4 | 1.2 | 1.2 |
| E. Witness cuts (proposed) | 89.5% | 8.1% | 1.9% | 0.5% | 7.4 | 2.2 | 1.2 | 1.2 |

![Figure 1. Exact diagnoses against mean cost. Up and to the left is better. The middle panel has no reference instruments. In the right panel the shaft also stays coupled.](figures/tradeoff.png)

*Figure 1. Exact diagnoses against mean cost. Up and to the left is better. The middle panel has no reference instruments. In the right panel the shaft also stays coupled.*

**Asking helps a lot.** The passive record alone gives a unique answer in 5.5% of cases, because a wide class of faults looks alike. Targeted experiments raise this to about 90%. Against the fixed programme with early stop, witness cuts gained +23.3 [+20.5, +25.9] points at 40% of its cost. Experiments per investigation fell from 3.5 to 2.2 and time from 5.4 to 1.2 minutes. So adaptive choice does reduce uncertainty with fewer observations and less energy (1.2 against 4.3 kJ).

**My planner is not the best chooser.** Greedy information solved 91.6%. The difference is −2.0 [−4.1, −0.2] points with cost −0.2 [−0.5, +0.1]. Most of it comes from one scenario: in healthy but aged motors, greedy keeps collecting cheap evidence and reaches 50%, while the witness planner decides that its target is out of reach and stops at 20%. Stopping early is honest but too cautious here.

**D-optimal design and shaking harder are poor choices.** They gather information about constants that do not matter for the question. D-optimal solved 66.6%, heuristic excitation 43.3%.

**Table 11. Information and computing, main suite. Decision time includes only choosing the next experiment, measured in Python with four jobs in parallel.**

| Policy | Information per experiment, nats | Remaining uncertainty, nats | Decision time, ms |
|---|---|---|---|
| A. Passive anchored | none | 0.79 | 0 |
| B. Fixed programme | 0.09 | 0.28 | 1 |
| B2. Fixed, stops early | 0.14 | 0.31 | 1 |
| C. Heuristic excitation | 0.07 | 0.49 | 2 |
| C2. Cheapest first | 0.05 | 0.53 | 1 |
| D. Classical D-optimal | 0.14 | 0.29 | 6 |
| D2. Greedy information | 0.25 | 0.19 | 38 |
| E. Witness cuts (proposed) | 0.27 | 0.19 | 351 |

![Figure 2. Exact diagnoses by scenario.](figures/scenarios.png)

*Figure 2. Exact diagnoses by scenario.*

### 10.2 Fewer tools and harder conditions

**Table 12. Exact causes / confident errors / mean cost**

| Suite | Motors | Witness cuts | Greedy information | Fixed, stops early | D-optimal |
|---|---|---|---|---|---|
| No reference instruments | 30 | 67% / 1% / 10.2 | 71% / 1% / 11.8 | 65% / 0% / 15.9 | 61% / 1% / 10.2 |
| Coupled motor, no instruments | 30 | 61% / 1% / 13.7 | 65% / 1% / 14.6 | 10% / 0% / 11.5 | 37% / 1% / 10.3 |
| Friction reference lost, no instruments | 40 | 82% / 0% / 11.2 | 85% / 1% / 11.7 | 73% / 1% / 16.0 | 67% / 0% / 12.1 |
| Stronger unknown physics | 30 | 81% / 2% / 7.6 | 88% / 2% / 7.7 | 60% / 1% / 18.1 | 52% / 2% / 9.4 |
| Voltage-sensor fault, not on the list | 30 | 0% / 53% / 13.0 | 0% / 63% / 11.4 | 0% / 30% / 32.0 | 0% / 33% / 14.6 |

**Without instruments** the exact answer is found in about two thirds of cases. Witness cuts cost less than greedy (−1.6 [−2.3, −1.1] points) but also solve less (−3.5 [−6.7, −0.4]). **With the shaft coupled and no tools**, a fixed programme is almost useless (10%), since most of its steps are not available. Choosing well still reaches 61% to 65%.

**After the friction reference is lost**, for example by re-greasing, theory suggested that planning ahead would win. It did not: −3.3 [−8.3, +1.3] points.

**With stronger unknown physics**, witness cuts lose more than greedy (−7.3 [−10.2, −4.4] points), and 8% of cases end as “unexplained”. Confident errors stay at 2.3%.

**A fault outside the list** is the weak spot. A wrong voltage gain cannot be expressed by any hypothesis, yet 53% of witness verdicts and 63% of greedy verdicts named something else with confidence. No case was flagged as unexplained. The gauge theorem explains why: a voltage gain is equal to a set of changes in the motor. So the fit is good and the answer is wrong. More tests of fit cannot repair this. The voltage sensor needs its own reference check.

**Do experiments deliver what was predicted?** Yes, on average. In 1808 single experiments on 12 machines, predicted gains between 1 and 3 nats gave 1.9 on average (predicted 1.9), and gains between 3 and 10 gave 6.1 (predicted 4.8).

**Does the system name what is missing?** On 12 further machines, 71 investigations with the coupled motor alone stayed open. In 70 of them the planner named an experiment that needs a tool or access to the shaft. With everything allowed, 90% were then resolved by witness cuts, 96% by greedy information and 94% by a fixed list of instruments at twice the cost, all without a wrong verdict.

### 10.3 Criteria

**Table 13. Round 2 against the criteria**

| Criterion | Meaning | Result | Observed |
|---|---|---|---|
| C1 | better than fixed with early stop | pass | solved +23.3 [+20.5, +25.9] points; cost ratio 0.40 |
| C2 | errors at most 5% | pass | errors 0.5%; false alarms on healthy 0.0% |
| C3 | at most 3 points below greedy at no higher cost, main | pass | solved −2.0 [−4.1, −0.2] points; cost −0.2 [−0.5, +0.1] |
| C4 | +5 points over greedy, friction reference lost | **fail** | solved −3.3 [−8.3, +1.3] points; cost −0.4 [−1.2, +0.3] |
| C5 | better than D-optimal | pass | solved +23.0 [+20.0, +25.9] points; cost −3.0 [−3.4, −2.6] |
| C6 | +50 points over passive | pass | solved +84.1 [+81.6, +86.6] points |
| C7 | certificate not violated | pass | 185 pairs; corrected p: inference model 0.89, full simulator 0.12 |
| C8 | errors at most 10% under mismatch | pass | errors 2.3% |
| C9 | at most half confident errors on an unknown fault | **fail** | confident wrong statements 53.3% |
| C10 (old) | all true values inside the envelope | **fail** | largest true values 79.8 °C, 4.50 A, 344 rad/s |
| C10a | current and speed inside | **fail** | largest true values 4.50 A, 344 rad/s |
| C10b | winding not above duty or 70 °C | pass | 0 of 17584 episodes above, worst −4.85 K |
| C11 | under 1 s per decision | pass | 351 ms per decision |
| C12 | overheating warning | pass | 83 of 83 hot motors warned, 26 of 2267 others |

### 10.4 Which experiment settles which ambiguity

![Figure 3. Least separation bought by one run of each experiment, median of 12 machines. 18.4 guarantees an error below 5% between two equally likely explanations (linear Gaussian model). Values near zero mean that the experiment is useless for that pair, however long it runs.](figures/separation.png)

*Figure 3. Least separation bought by one run of each experiment, median of 12 machines. 18.4 guarantees an error below 5% between two equally likely explanations (linear Gaussian model). Values near zero mean that the experiment is useless for that pair, however long it runs.*

**Table 14. Separation when every experiment of a class is run three times (safety screen off)**

| Pair | Loaded only | + uncoupling and lock | + instruments |
|---|---|---|---|
| friction or unknown load | 17 | 26 | 26 |
| magnet or encoder scale | 25 | 56 | 177 |
| magnet or encoder scale, friction baseline lost | 26 | 51 | 182 |
| cooling or warm surroundings | 29 | 49 | 54 |
| cooling or thermistor | 40 | 80 | 107 |
| warm surroundings or thermistor | 1.4 | 1.6 | 59 |
| resistance or thermistor (hot copper) | 30 | 31 | 34 |
| resistance or current gain | 32 | 38 | 44 |
| current offset or friction | 45 | 46 | 47 |

* **Friction or load.** Loaded experiments reach 17, through housing heat and the coast-down. Uncoupling adds more in a single run than any loaded test.
* **Magnet or encoder.** A tachometer settles it at once. Without one, a known added torque or an idle coast-down with trusted inertia works, as the gauge theorem predicts. The loaded tests are not at zero although theorem 1 says they reveal nothing by themselves. The gain comes from commissioned friction and inertia, which act as references.
* **Warm surroundings or thermistor.** 1.6 without a second thermometer, even with the shaft uncoupled and the rotor locked. This ambiguity stays open, and the correct output is to ask for a thermometer.
* **Cooling or a changed environment, resistance or hot copper, sensor or physical fault.** These can be separated with the right contrast: air temperature, a cold resistance test, a current clamp.
* **Ageing or degradation.** Not in the table, because no experiment separates them (theorem 4).

### 10.5 Two weak experiments that are strong together

![Figure 4. Magnet or encoder after the friction reference is lost. Median of the 12 of 12 machines where this pair of tests had the strongest synergy.](figures/synergy.png)

*Figure 4. Magnet or encoder after the friction reference is lost. Median of the 12 of 12 machines where this pair of tests had the strongest synergy.*

Idle coast-down alone gives 2.1, because the deceleration is friction over inertia and friction is unknown. Idle at two speeds gives 0.1, because it shows friction only relative to the magnet. Together they give 17.4. This is the counterexample of section 6.6 in a motor. In practice it mattered little: greedy information still picks one of them for other reasons, and after that the second looks good.

### 10.6 Does the certificate hold?

![Figure 5. Error of the best test between the two witness states against the stated bound, 185 pairs. Left: 800 simulated decisions per pair. Right: 32 decisions per pair in the full simulator.](figures/certificate.png)

*Figure 5. Error of the best test between the two witness states against the stated bound, 185 pairs. Left: 800 simulated decisions per pair. Right: 32 decisions per pair in the full simulator.*

In the inference model the measured error follows the bound closely, so the certificate is tight there. No pair violates it significantly (corrected p = 0.89). In the full simulator most pairs are as hard as stated or harder (corrected p = 0.12). That test is weaker, with 32 decisions per pair. One pair had 9% errors against a stated 36%, which is suspicious even though it is not significant after correction. Physics that the model does not know can carry usable information, so the certificate is only as good as the model.

In round 1, one of 187 pairs crossed the corrected limit in the inference model, and the criterion failed by its rule. I repeated that pair with 160,000 decisions and found an error of 14.0% against a bound of 14.1%. So it was chance, and the round 1 result stays recorded as a failure.

### 10.7 Planner and ablations

Across 7211 plans, 99.85% were proven cheapest for their targets, with a mean of 17 cuts and 9.8 rounds (maximum 60). Against brute force on random problems the planner was exact every time.

**Two of my design choices did not pay off.** On the first 15 machines, the standard version solved 87.9%. Treating correlated noise as independent, with the same total variance per value, solved 91.2%, with errors at 0.4%. The careful noise model was more cautious than this simulator required. Asking for the full guarantee of theorem 5 on every pair solved 91.7%, with 0.8% errors, at more cost and almost three times the decision time. These are single comparisons on few machines, so I did not change the method after seeing them.

### 10.8 Practical identifiability

The passive record gives full numerical information on few directions. With every unknown scaled by a typical healthy change, 13 of 18 directions carry less than one unit of Fisher information, that is, less than the commissioning reference already gives.

**Table 15. One standard deviation for a healthy motor, median of 12 machines**

| Quantity | Uncertainty before the passive record | After it |
|---|---|---|
| Resistance | 2.2 % | 2.2 % |
| Magnet constant | 1.0 % | 0.4 % |
| Friction | 8.4 % | 7.5 % |
| Cooling | 5.5 % | 4.8 % |
| Load torque | 30.0 mN m | 1.4 mN m |
| Encoder scale | 0.36 % | 0.35 % |
| Thermistor bias | 0.56 K | 0.52 K |
| Air near the motor | 1.00 K | 0.74 K |
| Winding conductance | 22 % | 20 % |

## 11. Negative findings

* **The main planner lost to a simpler one.** Greedy information solved more cases in every suite in which a correct answer exists.
* The rejection rule fixed in advance says: without a significant advantage in any suite, do not recommend the planner. Its only significant advantage is lower cost without instruments and with the coupled motor, and it buys that with fewer solved cases. I treat the rule as triggered.
* **Synergy exists but did not matter.** The pair of tests in figure 4 is a real example, but a greedy planner reached the same place by another route.
* **One assumed constant caused most errors in round 1**, and my first explanation for it was wrong.
* **The speed limit was broken.** The screen assumed an encoder error only while an encoder fault was still a live explanation. The highest true speed in round 2 was 344 rad/s against a limit of 330. The corrected screen always assumes that the encoder may read 10% low. In a repeat of the encoder scenario on 80 motors with five policies, the highest true speed fell from 337 to 304 rad/s and no episode exceeded the limit. Over all scenarios on 16 motors the share of solved cases did not change. This repair was made after round 2 and has only this one test.
* **Winding above 70 °C.** The highest value was 80 °C, always on motors whose normal duty alone would get hotter still. The warning caught all 83 such motors, and 26 of 2267 others were warned without need.
* **Unknown faults get wrong names.** See 10.2.
* **Correlated-noise modelling and the stricter guarantee** gave no benefit or the opposite of what I expected. See 10.7.
* **Compact memory is not free.** The constant-memory version solved 75.0% instead of 90.6%. See 12.2 for why this comparison is partly unfair.
* **Baseline B looks weak without tools** partly because its list was written for a workshop with tools. A better fixed list may exist.

## 12. NeuroCore and embedded relevance

### 12.1 What a spiking core could and could not do here

**Table 16. NeuroCore ideas against this problem**

| Idea | Assessment |
|---|---|
| Event-driven evidence | Useful as a principle: evidence is added only when an experiment ends. That is an ordinary interrupt with one matrix update. Spikes add nothing measurable. |
| Persistent hypothesis memory | Useful, and needs no neurons. The evidence of a whole investigation fits in one matrix, one vector and one number (12.2). |
| Temporal prediction | Needed for coast-down and warm-up curves. The physical model does this with 18 parameters. A learned predictor would need data from faults that nobody has. |
| Sparse uncertainty | Partly. After the passive record only a few explanations stay above 0.3% probability. The covariance itself is dense, because the parameters trade against each other. Dropping the off-diagonal terms would remove exactly the ambiguity we look for. |
| Context-dependent policy | A small table of stored plans per ambiguity could replace online planning. Not tested. |
| Spiking planner | Rejected. The planner solves small linear systems and an integer programme. I see no advantage in a spiking form and made none up. |

NeuroCore could still be useful upstream, for example to detect that a new passive record is worth taking. It should hand over a time-stamped record and not a verdict.

### 12.2 Bounded memory

I tested a version that throws the raw data away. Each experiment is linearised once and folded into 190 single-precision numbers (760 bytes), however long the investigation runs. Only the first record is buffered until it is folded. On 128 held-out episodes, both versions gave the same verdict in 82.0%. The full calculation named the exact causes in 90.6% and the compact one in 75.0%. Confident wrong statements were 0.8% and 0.0%. The comparison favours the full version, since it also decided when to stop and therefore often sits just above the 95% line. The mean change of the true cause’s probability was 0.018.

### 12.3 Architecture proposal

```
sensors -> bin averages (fixed buffer) -> fold into evidence (18x18 matrix, vector, scalar)
        -> 88 hypotheses scored one after the other -> survivors, at most 8
        -> planner on a gateway or workstation -> proposal (data only)
        -> person decides -> independent safety controller keeps authority
```

**Table 17. Footprint**

| Item | Value | Status |
|---|---|---|
| Evidence memory | 760 bytes | exact count |
| Commissioned reference | about 808 bytes | exact count |
| Working matrices, three 18×18 | about 3.9 kB | exact count |
| Folding and scoring all 88 hypotheses | 4.2 ms | measured in Python on one x86 server core |
| Same work on a microcontroller | order of 1 million floating-point operations, so roughly 10 to 50 ms at 20 to 100 MFLOP/s | **estimate**, no hardware used |
| One planning decision | 351 ms (greedy: 38 ms) | measured in Python, four jobs running side by side |
| Planner on a microcontroller | not recommended, because it needs an integer-programme solver | judgement |
| Energy | not known | not measured |

Planning happens a few times per investigation and people need minutes to carry out a proposal. Speed is therefore not a reason to compress it.

## 13. Laboratory protocol for a future, human-approved test

Nothing here may start without a named responsible person, a written risk assessment and an independent safety controller with its own sensors.

### 13.1 Machine and instruments

**Table 18. Set-up**

| Item | Requirement |
|---|---|
| Motor | 24 V brushed DC motor, 10 to 30 W, with data sheet, two identical units if possible |
| Load | hysteresis or eddy-current brake with torque transducer, ±0.5 mN m; a coupling that can be separated |
| Working sensors | voltage ±0.1% and current ±0.5% sampled at 10 kHz or faster and averaged over 1 s; encoder; thermistor on the housing |
| Independent references | optical tachometer ±0.05%; current shunt or clamp ±0.5%; calibrated housing and air thermometers ±0.3 K; four-wire winding resistance |
| Protection | guard over the rotating shaft; fuse; hardware overcurrent trip; thermal switch near the winding; emergency stop |

### 13.2 Operating limits

The lower of the data-sheet limit and these values applies: winding 70 °C (from four-wire resistance after each stop), housing 60 °C, current 5 A for at most 10 s and 1.5 A with a locked rotor, speed 330 rad/s, voltage 23 V. An independent device trips at these values, and the diagnosis software has no access to it.

### 13.3 Steps

* **Commission.** Run the 15 commissioning experiments once with the reference instruments, starting cold, ending warm. This includes the magnet’s temperature coefficient: idle voltage at two temperatures at least 20 K apart. Accept if chi-square per value is between 0.5 and 1.5 and all constants repeat within twice their stated uncertainty on a second day.
* **Healthy repeats.** Ten investigations on different days, with different loads. The operator hides the load value.
* **Reversible faults, one at a time, blinded.** Series resistor in the supply lead between the voltage sensor and motor (+20 to 30% of R). Scale factor in the encoder signal (±6%). Offset in the current signal (±0.2 A). Resistor in series with the thermistor (±5 K). Added drag on the motor side of the coupling. Reduced airflow or an insulating sleeve. Heated air around the motor (+6 K).
* **Magnet.** Do not demagnetise a motor. Use a second motor or winding with a torque constant about 10% lower and the first motor’s commissioning data.
* **For each case.** Take a 15-minute passive record at two speeds. Let every planner propose its next step from the same record. A person approves, changes or refuses each step and notes the reason. Randomise the order of the planners.

### 13.4 Measurements and stopping

* Record the proposal, the predicted separation, the raw signals, the realised change of evidence, time, energy, the highest winding temperature and the verdict.
* **Stop a run** if any protection trips, the winding is within 5 K of its limit, the current is 10% above the prediction, there is unexpected noise or smell, or two experiments in a row fail the fit test.
* **Stop the campaign** if one proposal would have broken the envelope according to the independent sensors, if two confident wrong verdicts occur in the first ten healthy or single-fault runs, or if commissioning does not repeat.
* **Success** means at least 80% exact causes and at most 5% confident errors in at least 60 blinded runs. With 60 runs and no error, the 95% upper limit on the error rate is still about 5%, so 60 runs cannot support a stronger claim.

## 14. Limitations

* Everything is simulated. I wrote both the simulator and the diagnosis, so their errors may share causes, although the simulator contains effects that the diagnosis does not know.
* The hypotheses cover at most two simultaneous faults from a fixed list. A fault outside the list can be blamed on something else.
* Bayesian probabilities depend on priors that I chose. They are not failure rates.
* The guarantee in theorem 5 needs a linear model, Gaussian noise and a plan fixed in advance. The adaptive loop has only empirical error rates.
* The experiments have fixed shapes. No waveform was optimised.
* The certificate of theorem 7 depends on the noise model, on the menu and on the assumption that experiments do not influence each other.
* Costs are placeholders. Operator time, access to the shaft and production loss will change the choice of experiment.
* Baseline A uses the anchored principle (commissioned reference, tolerance, set of surviving causes) inside the common inference engine. It is my re-implementation and not the code on the draft branches.
* A brushed DC motor is the easiest case. Induction and synchronous machines need their own models and their own ambiguity analysis.
* I read prior work mostly as abstracts and search extracts.

## 15. Decision

**Table 19. Decision**

| Part | Decision | Reason |
|---|---|---|
| Asking for experiments when evidence is short | **adopt for laboratory testing** | largest effect in the study |
| Greedy information as the chooser | **adopt** | more cases solved in every suite with a correct answer, about ten times faster, simpler |
| Witness planner as the chooser | **reject** | no advantage in solved cases |
| Witness certificate and “what is missing” | **keep, optional** | the only part that can say “no permitted experiment will settle this” |
| Gauge analysis as a check on every claimed diagnosis | **adopt** | costs nothing at run time and shows which reference is needed |
| Overheating warning and corrected speed screen | **adopt as advice** | the independent safety controller stays in charge |
| Spiking version | **reject** | no measurable advantage found or expected |

## 16. Strongest new contribution and how to break it

> **Strongest contribution.** For active diagnosis with nuisance parameters, one object, the witness pair, does three jobs. Each witness gives one linear cost inequality that every adequate plan must satisfy. Together they give a provably cheapest plan. A witness that survives the whole permitted menu becomes a lower bound on the error of every policy, adaptive or not. So the system either names the cheapest separating plan or names the two machine states that nobody can tell apart with these experiments.

The parts are known: worst-case separation from T-optimal design, exchange algorithms from semi-infinite programming, Bhattacharyya and Neyman–Pearson bounds. I found no source that joins them for nuisance-laden active diagnosis with a certificate of impossibility. My search was limited, so this is a claim about what I found and not a claim of priority.

### The smallest experiment that could falsify it

**One motor, two set-ups, two runs.** The theory says that a warm-air enclosure on one day and a biased thermistor on the other cannot be told apart with confidence by any permitted experiment, unless a second thermometer is allowed.

* **Run A:** an enclosure keeps the air at the motor 6 K above the room thermometer. **Run B:** open air, and the thermistor signal shifted by +6 K. Commission the motor once before.
* In each run, take the 15-minute passive record and then all 16 experiments that need no reference instrument, once each. That is about 1.5 hours of running time per run, plus handling.
* Compute the evidence ratio between the two explanations. In a simulated dry run on 40 motors (80 runs) it favoured the truth in 82% of runs but never by more than about 20 to 1, in either direction. **If either run gives more than 150 to 1, for either explanation, the claim is falsified.** Then the physical model or its noise model has missed a usable signal, or invented one.
* Then allow the air thermometer. The prediction is a ratio above 1000 to 1 for the truth in both runs. The dry run reached this in every case. A smaller ratio would falsify the claim that the witness names the missing evidence.

In software, the claim fails if one instance is found where the planner’s cost differs from brute force, or where a test beats the bound beyond statistical error. The tests in the archive look for both.

## 17. Reproduction

The archive contains the source, tests, verification scripts, criteria, results and guides. `docs/REPRODUCE.md` gives the commands. All machines are generated from seeds, so no data set is needed. `docs/GITHUB_INTEGRATION.md` describes a separate advisory package. No repository was changed and nothing was pushed.

## References

1. Raimondo and others, Design of active inputs for set-based fault diagnosis, 2013. <https://ieeexplore.ieee.org/document/6580382>
2. Active model discrimination by mixed-integer optimisation. <https://par.nsf.gov/servlets/purl/10411873>
3. Tzortzis and Polycarpou, distributionally robust active fault diagnosis. <https://www.arxiv.org/pdf/2108.05091>
4. Duarte, Wong and Atkinson, T-optimal designs by semi-infinite programming. <https://pmc.ncbi.nlm.nih.gov/articles/PMC4909360>
5. Mogalle and others, T-optimal designs by adaptive discretisation. <https://arxiv.org/pdf/2208.13439>
6. Skanda and Lebiedz, robust design for discrimination of dynamical systems. <https://ar5iv.labs.arxiv.org/html/1101.3663>
7. Online input design for discrimination of linear models (Bhattacharyya bound). <https://ar5iv.labs.arxiv.org/html/2401.05782>
8. Garivier and Kaufmann, optimal best-arm identification (Track-and-Stop). <https://arxiv.org/pdf/1602.04589>
9. Optimal learning for structured bandits (Graves–Lai bound, solved through its dual). <https://arxiv.org/pdf/2007.07302>
10. Golovin, Krause and Ray, near-optimal Bayesian active learning with noisy observations (EC²). <https://arxiv.org/pdf/1010.3091>
11. Villaverde, observability and identifiability of nonlinear systems. <https://arxiv.org/pdf/1812.04525>
12. Symmetries and structural identifiability. <https://arxiv.org/pdf/2410.03757>
13. Rank deficiency in parameter estimation of synchronous machines. <https://ar5iv.labs.arxiv.org/html/2209.05094>
14. Motor identification from no-load and coast-down tests. <https://uni-obuda.hu/journal/Sziki_Szanto_Adamko_144.pdf>
