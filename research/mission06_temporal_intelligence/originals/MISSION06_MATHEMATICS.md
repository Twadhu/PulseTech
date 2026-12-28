# Mission 06: mathematics

Four kinds of statement are kept apart: **Theorem** (proved here under the listed assumptions), **Empirical** (measured in simulation),
**Conjecture**, **Engineering assumption**. Checks: `tests/test_mission06.py`, `experiments/separation6.py`, `experiments/memory_study.py`.

## 0. Model of one session

`y = f(x, u) + e`. x: commissioned parameters and tolerances. u[bin, port]: an unknown perturbation at one of nine places of the motor
(friction, magnet, resistance, current sensor, voltage sensor, encoder, housing sensor, cooling, winding path) or two of the surroundings
(air, load). e: Gaussian with the commissioned covariance C. `B_p = df/du_p`, `S = df/dx`.
A process hypothesis is `u_p = s_p L a, a ~ N(0, I)`; L comes from one of five operators: *state* (arbitrary continuous law of speed, current,
temperature), *memory* (what a follower with 3, 100 or 400 s lags behind), and Ornstein-Uhlenbeck courses of 8, 120 and 1500 s.

**Engineering assumptions.** Sizes s_p are the declared material sizes; bins of 0.5 to 30 s; one unknown mechanism per hypothesis plus at most one
listed cause; Laplace approximation at the mode.

## 1. Observability of a time-dependent place

**Theorem 1 (what an experiment can show).** In the linearised model, port p leaves the data distribution unchanged for every course iff `B_p L = 0`.
Two ports p, q can be confused by some pair of courses iff `range(B_p L) ∩ (range(B_q L') + range(S P^1/2))` contains a non-zero vector.
*Proof.* The data are Gaussian with mean `f + B_p L a`. The first claim is immediate. For the second, a common vector gives two courses with the
same mean, hence the same law; conversely equal laws need equal means. ∎

The graded version used in the study is `d^2(d; q) = min_a |d - B_q L' a|^2_C + |a|^2 = d'(C + B_q L'L'^T B_q')^-1 d`. Half of it is, in nats, how much an
experiment speaks for the true course against the best course of the rival. If it is small, no analysis of that record can decide.

**Theorem 2 (surroundings and cooling are aliases).** Let `C T' = q - G (1 + g(t)) (T - A - δ(t))` with `T(t) ≠ A`. For every air course δ with cooling
intact (g = 0) the course `g(t) = -δ(t) / (T(t) - A)` with δ = 0 gives the same T(t).
*Proof.* `(1 + g)(T - A) = T - A - δ`; both equations and initial values coincide. ∎
So no function of housing temperature, voltage, current and speed separates them. A temperature sweep separates only *constants*. The air
thermometer separates them because it reads `A + δ` directly. *Counterexample for the converse:* the diagnosis "cooling is losing strength" from housing
data alone is never safe without an air reading.

**Theorem 3 (slow sensor).** A first-order sensor `τ r' = T - r` has error `r - T = -τ r'`, bounded by `τ max |T'|` when it starts settled; it vanishes in steady state.
*Proof.* First identity: definition. r is a weighted mean of past T with weights `exp(-s/τ)/τ`, so `|T - r| <= ∫ exp(-s/τ)/τ · s max|T'| ds = τ max|T'|`. ∎
A steady record therefore contains nothing about τ (B L_memory = 0). Moreover the reading r(t) is the exact reading of a sound sensor on a housing with heat
input `q + C(r' - T') + G(r - T)`: from the housing channel alone a slow sensor and a changing heat flow are aliases. The winding resistance (voltage) follows T, not r, and breaks the alias.

**Theorem 4 (genuine heat, biased sensor, cold check).** With an unknown constant bias b and unknown constant G, one steady state `r = b + A + q/G` does not determine (b, G).
If the motor is known to have the temperature of the air, `r - A = b` exactly. At standstill one resistance reading `R(1 + α(T_w - 25))` does not separate R from T_w; the same cold record does.
*Proof.* One equation with two unknowns has a one-parameter family of solutions; at `T = A` the unknown G drops out. ∎

**Corollary (two witnesses are not two independent witnesses).** The heat balance `T_B` starts from the housing reading. The start error decays as `exp(-t G / C_h)`:
about 20 % is left after 15 minutes. `T_B` becomes independent of the housing sensor only with time or after a cold check. Both witnesses use the
current reading, so an error of the current sensor is common to both.

## 2. Temporal absorption

**Theorem 5.** Let healthy tolerances x ~ N(0, P) be estimated from `y = S x + B u + e`. (a) If the model has no process, the estimate absorbs `A u`, `A = (P^-1 + S'C^-1 S)^-1 S'C^-1 B`.
(b) If the model has the process with covariance K, it absorbs `A_K u`, `A_K = (P^-1 + S'(C + BKB')^-1 S)^-1 S'(C + BKB')^-1 B`. As `K = kI, k → ∞`, `A_K → (P^-1 + S'MS)^-1 S'M B = 0`, `M = C^-1 - C^-1B(B'C^-1B)^+B'C^-1`.
*Proof.* Posterior means of the two Gaussian models; the limit of the inverse is M by the Woodbury identity, and `M B = 0`. ∎
Reading: competing with the fault process removes absorption, at the price that healthy directions inside `range(B)` stop being learned at all. This is the time-dependent
form of the trade-off of the continual-learning mission: whatever is protected from absorption cannot be adapted.

## 3. Evidence

**Theorem 6.** Let every hypothesis class be a fixed prior mixture and let experiments and the stopping time depend only on past data. If the data come from class k (parameters drawn from its prior),
`E_t = p(data_t | all other classes) / p(data_t | k)` is a non-negative martingale with mean 1, so `P(sup_t E_t >= 20) <= 0.05`. The set of classes with `E < 20` contains k at all times with probability at least 0.95.
*Proof.* Conditional on the past, the next record has the same design under both; the ratio of predictive densities has conditional mean 1. Ville's inequality. ∎
Restricting a class to *material* deviations keeps this property, because the restricted prior is again a fixed prior: evidence is multiplied by `P(material | data) / P(material)`.

**What the theorem does not cover.** (i) A fixed truth outside the prior mixture, (ii) the Laplace approximation, (iii) the three-fold size alternative, which is computed only when a path asks for it: leaving it out lowers the
evidence of that class and makes its rejection easier, not harder, (iv) a wrong simulator. World B and world C are run to see what (iv) costs.

**Theorem 7 (unexcited mechanism).** If `B_p L = 0` for every permitted experiment, the posterior of that course is its prior after any investigation. No rule can state "healthy" with a bounded error over that class; it can only list the class as not verified.
*Counterexample in the evaluation:* friction that starts beyond the permitted speed.

## 4. Memory over visits

Visit t in context c: `z_t = h(c_t) + F_t + e_t`. Healthy behaviour is a function of the context. F is a fault.

**Theorem 8 (context-locked fault).** Let world 1 have healthy effect `h(k) = d` and no fault, world 2 `h(k) = 0` and a fault `F_t = d` exactly when `c_t = k`. Every sequence of visits has the same law in both worlds, for every adaptive choice of contexts.
Hence for every rule `P_1(calls it a fault) + P_2(calls it healthy) = 1` if the rule must answer, and a rule that adopts d after enough repetitions in world 1 absorbs the whole fault in world 2.
*Proof.* The conditional law of z_t given the past and c_t is the same. So every event has the same probability in both worlds, in particular `P_2(adopts) = P_1(adopts)`. ∎
(With abstention the equality of the adoption probabilities is the statement.) Repeated exposure can therefore never justify a write into healthy knowledge. Only information from outside the visits can: an inspection or a verified repair.

**Theorem 9 (what the memory guarantees).** The verified layer changes only in `event`. Without events its fault assimilation is exactly 0. If inspections overlook a present fault independently with probability at most m, the probability that n inspections ever
write a fault into verified knowledge is at most `1 - (1 - m)^n <= n m`. The provisional layer never influences the verified one except through an inspection, and is erased by a repair.
*Proof.* By construction of the code (`test_no_visit_writes_verified_knowledge`); union bound. ∎
The size of one wrong write is not bounded by the theorem; the declared box penalises histories in which a healthy effect exceeds it.

**Theorem 10 (recurring fault).** If a fault of size D is present in some visits of the same context and absent in others, no function h explains the visits. With n1 visits with and n0 visits without the fault, the best healthy fit leaves a misfit of `|D|^2 n0 n1 / ((n0 + n1) σ^2)` (chi-square units).
*Proof.* The between-group sum of squares about the common mean. ∎ So recurrence helps detection as soon as the pattern is not a function of the context. Recurrence that is a function of the context is Theorem 8.

**When may what be updated?** Healthy knowledge: only at a verified event, for the inspected context. Fault hypothesis: at every visit. Provisional: a consistent change inside the box, with a request for inspection. Unresolved: a visit that no history explains (chi-square above the 99.9 % point).

## 5. Work

Diagnosis: with n rows, r process bins and H hypotheses of at most k free coordinates, one update costs `O(n r^2 + V r^3 + H k^3)`, V = 52 noise variants, and O(R r^3) for R refined hypotheses. The adaptive list has `L1 + beam * L2` entries (209 + 4 * 91, before duplicates are removed) instead of 1310 distinct ones.
Memory: `2 * beam` updates of `(K + 2)` states, `O(beam (K + 2)^2)`, constant storage for any number of visits.

## 6. Conjectures

1. Sparse libraries grow without bound for time-dependent faults while a fixed set of kernels at each place stays sufficient for faults whose spectrum lies between the bin length and the session length. Supported, not proved, by the evaluation.
2. For a planner that maximises the expected progress of the least separated live pair, the number of experiments is within a constant of the best adaptive design. Not examined.
