---
title: Certified Adaptive Intelligence and Mathematical Memory Dynamics
subtitle: NeuroCore / MachinePulse AI 2.0, Research Mission 03
date: 26 December 2026
---

# Abstract and scientific verdict

**Verdict: partial mathematical advance within the project; no demonstrated diagnostic advance over matched conventional methods.** We extend the stationary reference idea into time-varying, corruption-budgeted feasible memory. This study derives an exact scalar reachability recurrence, a drift-corrected quorum certificate, a sharper multitime linear-witness bound, and explicit lower bounds on identifiability and memory. These are conditional mathematical results, not claims of globally novel mathematics. The closest methods are robust set-membership state estimation and relaxed interval intersection. The independent falsification pilot shows why this distinction matters: an exact budgeted monitor has zero healthy false alarms and zero measured identifiable twin assimilation, but leaves 95.71% of healthy frames undecided, misses 8.19% of gradual fault time versus 1.87% for a clipped adaptive point estimator, and loses validity under out-of-envelope model error. Its tighter healthy-state estimate is not enough to justify deployment. Research must improve measurement identifiability and fault-change assumptions before adding neural complexity.

The supplied Closure Learning and Zone Learning results are separate simulation evidence. WCRM's original verification script was rerun and its JSON matched byte-for-byte; the other studies were inspected, not experimentally replicated. No physical validation, embedded implementation, measured hardware energy, repository changes or automatic actuation are claimed.

# Evidence boundary and research lineage

NeuroCore is a reusable event-driven neural engine. MachinePulse is a proposed industrial monitor for electric drives. NeuroSafe is an unrelated application of shared neural mechanisms and is preserved unchanged. This work does not authorize motor commands, shutdown or compensation. A separately validated safety system remains authoritative.

The archived WCRM work protects a stationary reference by conditional set membership under valid linear-witness bounds. Its exact linear support-bound tests are reproducible. Closure Learning's report admits invalidated first-round experiments due to inconsistent physical models, and describes a later simulation with healthy false alarms 1.30%, missed episode time 13.07%, fault assimilation 2.20%, six additional exact verdicts, gradual improvement 19.8%, cooling improvement 21.4%, cooling latency 360 rather than 357 seconds, and three wrong verdicts rather than two. Its mismatch false alarm rate is 10.9%. Its authors report no physical validation, integer or spiking implementation. These numbers are supplied, not new measurements.

The Zone Learning archive reports, for its fresh comparison, episode missed time 13.02% for the zone ablation, 13.22% for closure and 18.17% for frozen; wrong verdicts five for the zone ablation versus three for closure. Reported lifetime healthy false alarm rates are 0.029% and 1.318% for zone and closure respectively; the corresponding mismatch rates are 1.315% and 12.567%. Definitions, scenarios and denominator differ from our pilot. The report recommends against adopting the primary zone engine and identifies limitations in assumed physical structure. There is no physical, real-recording, embedded, spiking or measured power validation. We do not pool these numbers with the new study.

Original Closure and Zone ZIP integrity checks passed. The WCRM script was executed in a temporary isolated location and its result compared byte-for-byte. No original artifact was modified. Closure requires numba >= 0.61; the selected environment lacks numba. Zone's pinned numerical dependencies, including the specified NumPy, Numba and SciPy versions, were not available; no dependency shims were introduced. The original full Anchored, Closure, and Zone engines have not been matched on the new pilot. A static WCRM-inspired proxy is explicitly not the original engine. It would be scientifically wrong to assert a ranking against the original engines from this study.

Read-only repository inspection recorded draft PR heads: NeuroCore #13 ef444a1d25f5911923c93a3e8bfa922c6b21eca3; PulseTech #18 05867a1a615395f05848e00980de66f5bd014259; PulseTech #19 a670b9da9eb8ad3d1a977cea0bd6ffad4a20c3f2. These are historical observations, not integration bases or guarantees of present branch state. Archive publication by another agent is independent.

# State space and laws of memory evolution

Let the asset state at discrete sample t be physical operating variables x, observed context c, time-varying healthy parameters h, fault variables f, and uncertainty mode m. A known input u describes commanded speed/load. In a general nonlinear model,

$$x_{t+1}=F_c(x_t,u_t,h_t,f_t)+w_t,$$

$$y_t=G_c(x_t,u_t,h_t,f_t)+e_t.$$

A healthy reference is a feasible set H, not a single supposedly healthy weight vector. A joint state S contains possible tuples (x,h,f,m). Healthy evolution belongs to a specified set D, fault dynamics to V, noise to E. The context is a recorded operating regime, not a predicted fault label. Unknown context begins with a separately commissioned prior or wide unverified domain. Uncertainty comprises set widths, surviving modes, missing observations, budget states and an invalid flag. Learning state is the current constraint, update status and provenance. Memory state includes context-local certificate sets, provisional hypotheses, trusted anchors, bounded event counters and versioned checkpoint metadata. Decision state has three values: NORMAL, FAULT or UNKNOWN, with optional cause sets. This is a monitor, not a controller.

For a healthy coordinate, let the time-indexed reference domain be Theta. With known drift set D, the prediction is

$$H_t^-=(H_{t-1}\oplus D_t)\cap\Theta.$$

Here Minkowski addition represents all allowed increments. For a continuous-time differential inclusion, the reachable envelope follows from all admissible integrals of the increments between observations; in the constant independent convex case, the integral is the time span times D. A viability kernel, if available, intersects this envelope with states having at least one admissible continuation. Neither a viability kernel nor an invariant physical model has been computed for a real motor here.

**Proposition 1 (minimal unconditional expansion).** If each previous state in H and each increment in D may occur independently, and the only new restriction is the domain, the displayed prediction is the smallest set containing every feasible next state. Proof: each feasible next state is a sum in the intersection. Conversely every element of the intersection is the sum of at least one allowed pair. Any smaller set excludes a feasible pair. If state and increment are correlated, this expression is merely an outer bound. For a direction a, the support function of a Minkowski sum satisfies

$$s_{H\oplus D}(a)=s_H(a)+s_D(a).$$

This follows by independently maximizing each linear term. Scalar endpoints expand by the allowed negative and positive drift. A frozen reference (D=0) is not a valid model of genuine drift.

An observation is acquired as a constraint, not as trusted truth. Consolidation is intersection with a certified observation set or a union over permissible rejection histories. Expansion predicts legitimate drift; contraction removes only impossible hypotheses. Forgetting may remove proven-infeasible histories, or approximate sets only by outward enlargement with explicit loss accounting. Recovery is possible by retaining a plausible alternative hypothesis or by externally justified recommissioning; contradictory measurements never silently reset a certificate. Transfer between contexts is legal only with a justified transformation T and uncertainty U:

$$H_{c'}^{prior}\supseteq T(H_c)\oplus U.$$

If T has Lipschitz constant L, an input diameter d gives an upper diameter Ld plus the diameter of U. Without a validated relation no transfer guarantee exists. Provisional neural memory can rank candidate contexts but cannot certify them. An immutable commissioning record and append-only event log survive invalidation; bounded working memory is separate from archival storage.

# Candidate A: budget-labeled witness reachability (BLWR)

This candidate replaces one healthy reference by a finite family of feasible sets indexed by the number of rejected observations in the current aligned block. It is exact for the scalar lattice model below, not for a generic nonlinear physical process. Assume a known initial lattice set, Markov bounded integer increments, independent measurement membership intervals I, at most K arbitrary corrupted observed frames per aligned block of B frames, and known missingness. Let R propagate a set through its increment and domain constraints. X at index j is the set reachable with exactly j observations designated corrupt; accepting a corrupt frame that happens to satisfy the interval is permitted. Initialize X at j=0 with the prior and all other levels empty. Define X at j=-1 as empty.

$$X_t^j=(R(X_{t-1}^j)\cap I_t)\cup R(X_{t-1}^{j-1}).$$

The second term discards the observation using one budget token. Missing observations propagate all levels without consuming a token. At a block boundary, collapse the union into level zero and reset the other levels. The feasible reference is

$$H_t=\bigcup_{j=0}^{K}X_t^j.$$

**Theorem 2 (exactness and containment).** Under the assumptions, the uncapped recurrence enumerates exactly all scalar lattice states consistent with an admissible history and at most K rejections per aligned block. Proof by induction. Initially only the allowed prior exists. Any admissible history at the next frame either accepts the observation, requiring its successor in I and the same rejection count, or rejects it, consuming one token and placing no measurement condition on the successor. Both alternatives are precisely the two recurrence terms. Conversely each element of either term has a feasible predecessor and a history with the permitted count, by the induction hypothesis and definition of R. Missingness and block reset preserve this equivalence because neither constrains the measurement and future block budgets are independent. The true history rejects its actual corrupted frames, so its state belongs to the union. This proof does not say that the currently favored point, a selected branch, or the true rejection history is known.

Intervals are inclusive integers in the executable prototype. A vector can be handled by a joint set, but dimensions and correlations can make that expensive. The pilot instead tracks marginal h for each of three contexts, plus f1, f2 and total f. Each coordinate uses a separate conservative budget envelope. Each true coordinate remains contained by the scalar theorem, while combinations of marginals may not be jointly attainable. The algorithm is therefore exact per scalar reachability model, and outer-conservative for the joint state. It must not be described as exact joint diagnosis.

A contradiction (all branches empty) latches INVALID and returns an uninformative domain for internal bookkeeping, not a valid certificate. A missing observation does not imply a fault. Keep the last auditable checkpoint, record the contradiction, and require externally supported re-commissioning or an independently established alternative envelope. Checkpoint replay requires exact timestamp, context, previous bounds, counter state and configuration hash. There is no general recovery guarantee from arbitrary model error.

Given total fault set F and threshold tau, decide FAULT only if its lower endpoint is at least tau, NORMAL only if its upper endpoint is below tau, and UNKNOWN otherwise or when required certificates are invalid. The optimum of the maximum/minimum feasible fault value is a set-membership robust decision; a point estimate cannot override it. An individual cause is certified only by its own lower bound meeting the cause threshold. The objective is to minimize uncertainty or computational cost subject to preserving every feasible state, not to optimize held-out accuracy by discarding hypotheses.

**Corollary:** Under assumptions, a FAULT verdict cannot be a false positive relative to the threshold and a NORMAL verdict cannot be issued for a threshold-exceeding fault. This is a conditional logical statement, not a statistical confidence or real-world safety guarantee. UNKNOWN can occur indefinitely.

A scalar union of m disjoint intervals per budget level requires O((K+1)m) endpoints. Merge sorted intervals and form the exact recurrence with O((K+1)m log m) sorting cost; a linear merge is possible when sorted input is preserved. The number of components need not stay bounded over arbitrary observations. Capping is discussed below. Nonlinear generalizations would require an independently proven sound reachability operator, not simple reuse of scalar exactness.

# Candidate B: drift-corrected quorum witnesses (DCQ)

Candidate B retains a bounded block of observations instead of complete temporal rejection branches. For the n available observations, transport each interval to the current time through the healthy drift envelope:

$$I_{i\to t}=I_i\oplus[-(t-i)d_-,(t-i)d_+].$$

Then form the relaxed intersection

$$Q_t=\{x:\sum_{i=1}^{n} 1_{I_{i\to t}}(x)\geq n-K\}.$$

When n is no greater than K it imposes no constraint. The executable algorithm intersects with the propagated block-start anchor and previous outer set, so information can persist past the block. An endpoint sweep gives O(B log B) work and O(B) memory per scalar track. Exact membership in the relaxed intersection is not exact trajectory feasibility.

**Theorem 3 (containment and width).** Under the same drift and block corruption assumptions, at least n-K transported intervals contain the true current state; it also belongs to both propagated certified priors, so their intersection with Q contains it. If n>2K and Q is nonempty, let w be the (2K+1)-th smallest transported interval width. Then

$$\mathrm{diam}(Q_t)\leq w.$$

Proof: each of any two points in Q belongs to at least n-K intervals. Their covering index sets have at least n-2K common indices, so at most 2K intervals fail to contain both. Among the 2K+1 narrowest intervals, one must contain both points. Their distance is at most its width, hence at most w. Taking the supremum proves the bound. In particular, if 2K+1 observations have ages at most L and symmetric clean noise and drift bounds epsilon and rho, then diameter is at most 2(epsilon + rho L). A hull midpoint has absolute error at most half the diameter if the true point is in Q. This claim does not require a probability model. It is vacuous for too few measurements or wide intervals. The result is tight in some configurations (all intervals identical).

Counterexample to treating a relaxed block as a trajectory: at t=0 the only accepted value is 0, at t=1 it is 3, and maximum per-step drift is 1. At t=2 transported intervals [-2,2] and [2,4] intersect at 2 even though no admissible history connects the original clean observations. The sequential prior intersection may reject this particular history earlier. It does not turn arbitrary relaxed block constraints into complete trajectory constraints. DCQ is close to established q-relaxed set-membership estimation. The width order-statistic bound is useful for selecting witness recency and redundancy, but its originality is not established.

# Candidate C: clipped adaptive point estimation

A conventional alternative updates a healthy point with a clipped residual, independently for each context. It minimizes an incremental Huber-like loss with bounded gradient, not a worst-case feasible region. With witness w, gain alpha and clipping radius b,

$$\hat h_{t+1}=\hat h_t+\alpha\,\mathrm{clip}(w_t-\hat h_t,-b,b).$$

When all measurements are clean and unclipped, w=h+e, and incremental true drift is bounded by rho, the error magnitude obeys

$$|r_{t+1}|\leq(1-\alpha)|r_t|+\alpha\epsilon+\rho.$$

Proof: subtract the next true value, expand the affine update, then apply the triangle inequality. For 0<alpha<=1, iteration gives the transient decay (1-alpha)^t and asymptotic limsup at most epsilon+rho/alpha. This is conditional on staying in the unclipped regime, not a global convergence result. A rejected or missing update must be separately modeled; one clipped corrupt observation changes the point by at most alpha b, but repeated coherent corruption may move it arbitrarily over time within the domain. Steady drift may exceed the correction capacity. This method takes O(1) time and memory per coordinate; the median-window variant takes O(W log W) time and O(W) storage.

This candidate is rejected as a trusted authoritative memory mechanism, not as a practical estimator. It is the strongest matched adaptive diagnostic comparator in the gradual test. Traditional robust statistics, Bayesian filters and online optimization remain appropriate for provisional predictions; their credible intervals or regret bounds are not deterministic set containment without additional assumptions. A Bayesian latent-state model may represent model uncertainty and revisable prior probabilities, but misspecification and uncalibrated tails prevent conversion into a hard certificate. A constrained optimizer can search for feasible extrema (as in A) or minimize a robust loss (as in C); the former is sound only if its outer approximation or optimality is verified.

# Multitime memory witnesses

Generalize the WCRM linear witness from stationary healthy parameters to nonstationary parameters over a window. Let the i-th scalar measurement be

$$y_i=A_i h_i+B_i z+e_i,\qquad h_i=h_T-\sum_{j>i}d_j.$$

Here z is a shared nuisance coordinate vector, d are bounded increments, and A and B are known row maps. Let a be the target healthy direction, c_h and c_z prior centers, and lambda the witness vector. Define

$$m=a^T c_h+\lambda^T(y-Ac_h-Bc_z).$$

The error identity is

$$a^Th_T-m=(a-A^T\lambda)^T(h_T-c_h)$$

$$\quad-\lambda^TB(z-c_z)+\sum_j\left(\sum_{i<j}A_i^T\lambda_i\right)^Td_j-\lambda^Te.$$

For independent symmetric Cartesian boxes with component radii r_h, r_z, r_j and epsilon, the sharp support bound is

$$R(\lambda)=r_h^T|a-A^T\lambda|+r_z^T|B^T\lambda|$$

$$+\sum_j r_j^T\left|\sum_{i<j}A_i^T\lambda_i\right|+\epsilon^T|\lambda|.$$

**Theorem 4 (prefix-sum drift certificate).** The target belongs to [m-R,m+R]. Proof: substitute h_i into every measurement and collect the increment coefficients by time j, yielding the identity. The maximum of each linear term over an independent symmetric box is exactly its radius-weighted absolute coefficient sum. Signs can be chosen independently to attain the sum or its negative, so this is sharp over that Cartesian product. If physical constraints couple the terms, the formula remains an outer bound but need not be sharp. Minimizing R over lambda is a linear program after auxiliary absolute-value epigraph variables are introduced; sparsity may be constrained offline. This work does not claim global optimality for nonlinear models or use a probabilistic independence assumption.

The prefix coefficient is a strictly better or equal bound than summing independent per-measurement ages: apply the triangle inequality before summing the radii. Example: three equal A rows, lambda=(1,-1,1), nuisance B=(1,1,0), target a=1. The two prefixes are 1 and 0. If each increment radius is rho, their drift penalty is rho rather than 3rho for the separate-age bound. The new contribution to the project is explicit temporal cancellation in WCRM's certificate and a witness design criterion that prices the shared drift increments only once. This is a straightforward adaptation of linear support-function calculus, and not established as new to the literature. Tested with exact fractions on 160 random box examples; 72 had a strictly smaller temporal drift term. The simulation uses only same-frame witnesses, so there is no measured diagnostic improvement from this multitime extension.

# Geometry, separation and fundamental limits

For a smooth observation map, local healthy and fault derivatives J_h and J_f define directions in observation space. A whitened projection onto the complement of the healthy/nuisance tangent space, with a justified positive definite covariance metric, detects components of J_f u outside that space. This implies local first-order sensitivity only. It is neither a global identification proof nor a physical noise bound. Global identification requires separation of whole admissible healthy and faulty observation tubes. For twice differentiable maps, the neglected Taylor term is bounded locally by half a bound on the relevant Hessian norm times squared perturbation radius. Curvature may distinguish coincident tangents: G(h,f)=(h+f,f^2). At f=0 the fault direction is tangent to healthy variation, yet the second coordinate separates a fault if f^2 exceeds twice the component noise bound. Conversely G(h,f)=h+f has complete ambiguity no matter how many derivatives are computed.

**Theorem 5 (erasure separation limit).** Consider two fixed admissible trajectories, one healthy and one faulty. At each frame i, let their possible clean observations be sets U_i and V_i. In each aligned block each world may replace at most K frames by arbitrary observations. There is a common recorded sequence for both worlds if and only if in every block the number of frames with disjoint U_i and V_i is at most 2K.

Proof: at every disjoint frame, a common record must be corrupt in at least one of the worlds. The union of two K-element corruption sets has size at most 2K, proving necessity. Conversely partition the disjoint frames in each block into two groups of at most K. In the first group choose a clean value from the faulty world and mark the healthy observation corrupt; reverse in the second group. At nondisjoint frames choose any element of the intersection. The resulting common sequence uses at most K corruptions per world in each block. This shows sufficiency, assuming nonempty clean sets and unconstrained replacement. The theorem applies to fixed admissible trajectories and per-frame independent noise sets; coupled clean-noise trajectories may require a joint feasibility test. For entire trajectory classes, nonidentifiability exists if some pair satisfies the condition. Finding that pair is an additional global problem.

A decisive consequence is that a recent abrupt fault on a single frame can be consistent with either true change or one corrupted observation, even if previous observations are perfect. With a large permitted positive fault increment, the healthy-region upper bound can therefore remain above the alarm threshold. More sophisticated neural memory cannot create missing information. To certify NORMAL with useful availability, the design must justify a tighter physical fault-growth bound, trusted same-frame redundancy, or other evidence capable of defeating the ambiguity. Waiting for additional clean observations trades latency for distinguishability.

**Theorem 6 (adaptation-assimilation lower bound).** Suppose h and f enter the same measured direction and two worlds produce identical histories: legitimate healthy change h=s, f=0, versus unchanged healthy h=0, fault f=s. Assume both are allowed by drift and fault priors. Any estimator that sees only the common history emits the same point q. The normalized errors satisfy, for s nonzero,

$$\frac{|q-s|}{|s|}+\frac{|q|}{|s|}\geq1.$$

Proof: triangle inequality. The first term is adaptation error in the healthy world; the second is fault assimilation in the faulty world. The same inequality holds in expectation for randomized estimators by coupling their random draws. At least one error is at least 1/2 in expected normalized value. With bounded noise, overlapping allowed observation tubes suffice. If context, sensors, known interventions or distinct dynamics break the observational equivalence, the bound no longer applies to that pair. Thus no universal low-assimilation/high-adaptation guarantee can exist without distinguishability. Neither a confidence score nor a new name for memory solves it.

# Bounded memory, compression and failure accounting

A union of inclusive scalar lattice intervals can be compressed by merging two neighboring intervals and filling the gap, selecting the smallest gap first. This never excludes a feasible state. For adjacent endpoints a<b across the gap, the largest added point's distance to the original union is floor((b-a)/2) lattice units. Any added point is between the adjacent endpoints, hence closest to one of them; the farthest is a middle lattice point. The local loss is exactly that value. Repeated merging has a cumulative bound given by the sum of these local directed distances via the triangle inequality, before later constraints. Prediction under identical additive increments is nonexpansive in this metric. Intersection is not: sets {0,100} and {1,100} differ by one unit; intersection with {0,100} gives {0,100} and {100}, a distance of 100. For outer compression specifically, exact subsequent constraints preserve containment but may leave a spurious branch far from a remaining exact solution. Therefore no fixed global approximation error follows from local gap loss alone. Capped output must remain marked outer, not exact.

**Theorem 7 (restricted exact memory lower bound).** Suppose a static lattice has M discrete states, n distinct singleton observations and a rejection budget n-1. The feasible set is exactly the n observed states: each survives by accepting its own observation and rejecting the others, and all outside states must reject n. There are binomial(M,n) different possible feasible sets. A deterministic exact representation supporting arbitrary membership queries must distinguish them, and needs at least

$$\log_2\binom{M}{n}\ \mathrm{bits}$$

in the worst case (rounded upward for fixed-length storage). Proof by counting distinguishable outputs: if two differing sets share a representation then a query in their symmetric difference cannot be answered correctly in both. This restricts exact compression; it does not preclude approximate outer certificates, problem-specific sufficient statistics or event logs external to RAM.

Event-based computation can avoid expensive prediction on every silent tick when no intermediate constraints apply: evaluate the same cumulative drift reachability at the next event or query. A block boundary, observation loss, context change and invalidation must still update the budget/time semantics. In the scalar case ordered endpoints and integer addition, comparison and union suffice. A sparse neural readout can propose informative witnesses or select likely contexts, but the certificate itself must be a deterministic guard. Do not compress into latent neural weights without a proof of inclusion and a quantization error envelope.

Model mismatch is the major remaining problem. A nonempty feasible set only means some modeled history fits; it does not prove that the true trajectory lies in the model. Independently specified broad bounds can offer conditional coverage under the enlarged model, but choosing the narrow bound merely because it has not yet contradicted observations is unsound. If a union of alternative physical models is justified, certified decisions must hold for all plausible alternatives. Unbounded unknown corruption or mismatch admits no nontrivial deterministic assurance.

# Independent falsification pilot

## Model and protocol

The simulator is deliberately algebraic and independent of the historical motor physics. It is a counterexample and functionality test, not a realistic electric-drive twin. Three context-local healthy states drift on an integer lattice with scale 10,000. Fault amplitudes f1 and f2 are separate and may coexist, grow or decrease. Three readings have engineered opposing sensitivity:

$$y_0=h+f_1+f_2+e_0,$$

$$y_1=h-f_1+f_2+e_1,$$

$$y_2=h+f_1-f_2+e_2.$$

The healthy witness is (y1+y2)/2. Fault contrasts are (y0-y1)/2 and (y0-y2)/2. For shared bounded independent sensor errors, the witness error is at most the per-sensor bound. Every algorithm receives the same commissioned anchors, recorded context, observation masks and readings, and no true fault labels. Contrasts are particularly favorable to simple estimators because cancellation is exact in the nominal simulator; this is a deliberate falsification of the need for complex learning. Without these measurement directions, zero assimilation cannot be assumed.

The locked configuration uses B=12, nominal K=1 and broad K=2; clean sensor error bound 0.02, healthy drift bound 0.0045 per frame, possible fault increase 0.9, decrease 0.035, threshold 0.35 and healthy category total fault no greater than 0.05. The broad envelope allows error 0.08 and healthy drift 0.03. All computations in the certified tracks use integer endpoints with outward-safe rounding on the declared lattice. There is no proof yet for arbitrary continuous physical inputs quantized into the lattice.

Development seeds 41001-41003 and locked held-out seeds 42001-42012 are disjoint. We ran the development checks, then held-out without threshold tuning. The preregistration SHA-256 is 7ddb81db01eb593c2fde3b78f3a488730a27277e98d62f9170b82536c1a66e1f. There are 11 scenarios: healthy drift, gradual, abrupt, cooling, nonmonotonic, context switch, corruption, model mismatch, long retention, simultaneous faults and budget violation. Each has 180 frames except retention (360); 25,920 held-out frames per algorithm. The nominal aggregate excludes the two out-of-envelope stress scenarios, yielding 21,600 frames, 8,040 healthy and 11,148 threshold-exceeding fault frames; intermediate frames are excluded from those conditional denominators. This does not demonstrate whole-life retention or real distribution-shift generalization.

Mismatch adds a healthy drift component and fault-dependent sensor coupling; the broad envelope was specified independently before testing. Budget violation injects two corrupted frames per aligned block in the affected trace. No unknown context calibration is fabricated: context identity and three anchors are supplied, so the unseen context scenario remains untested. Context switching tests recurrence of known contexts only. The missingness, corruption and noise draws are coupled across methods and healthy twins to preserve a fair comparison.

Eight methods: BLWR exact, capped at two intervals per level, DCQ, independent broad BLWR, non-adaptive frozen point, Huber-clipped point, seven-point rolling median, and static WCRM-inspired proxy (zero drift/outlier allowance, deliberately outside its assumptions). The frozen point is an independent anchored proxy, not execution of the existing production Anchored Diagnosis engine. Original WCRM, Closure and Zone results are separate and not numerically ranked here. The relative improvement target uses the best matched adaptive point reference, Huber.

False alarms count FAULT / healthy frames; missed fault time counts NORMAL and UNKNOWN / fault frames. Determinate fraction includes all trial frames. Healthy UNKNOWN is separately reported, preventing low FA from hiding abstention. Twin assimilation is the absolute difference of the learned healthy midpoints in paired fault and no-fault traces divided by significant fault magnitude; only qualifying fault frames with the two complete healthy witness observations and no flagged synthetic corruption enter this score. For certification, learning coverage is fraction of frames with healthy-set contraction from the propagated reference, not just update occurrence; for point methods it is a healthy-point change after update. These are related but not identical measures. Healthy MAE measures midpoint error on all frames. Exact cause scoring includes threshold-exceeding frames whose nonempty true cause set matches the emitted set; wrong cause means a certified/emitted cause not in that true set, using the 0.20 individual threshold. Missing/empty verdicts are not counted as exact.

## Headline results

All numbers below are measured in this synthetic pilot. Baseline and proxy names refer only to this implementation. Percentages have been rounded.

| Method | FA % | Miss % | Determinate % | Healthy unknown % | Gradual miss % |
|---|---:|---:|---:|---:|---:|
| BLWR exact | 0.00 | 5.83 | 51.07 | 95.71 | 8.19 |
| BLWR cap 2 | 0.00 | 5.83 | 51.07 | 95.71 | 8.19 |
| DCQ | 0.00 | 5.99 | 50.61 | 96.16 | 8.19 |
| BLWR broad | 0.00 | 16.10 | 43.30 | 100.00 | 19.68 |
| Frozen | 0.14 | 2.44 | 98.21 | 1.82 | 1.87 |
| Huber | 0.14 | 2.47 | 98.21 | 1.82 | 1.87 |
| Median | 0.14 | 2.54 | 98.21 | 1.82 | 1.94 |
| Static proxy | 0.01 | 99.97 | 7.07 | 81.06 | 100.00 |

Table 1. Nominal aggregate and gradual scenario, source: held-out JSON. The static proxy violates its stationarity assumptions; its low false alarms are not evidence of correctness. The strongest candidate for conditional certification is BLWR exact, not the best diagnostic algorithm.

| Method | Learning % | Healthy MAE | Healthy/fault containment violations | Cause exact % |
|---|---:|---:|---|---:|
| BLWR exact | 65.25 | 0.01325 | 0 / 0 | 93.44 |
| BLWR cap 2 | 65.25 | 0.01325 | 0 / 0 | 93.44 |
| DCQ | 65.25 | 0.01325 | 0 / 0 | 93.14 |
| BLWR broad | 54.75 | 0.02244 | 0 / 0 | 81.65 |
| Frozen | 0.00 | 0.09514 | Not certified | 81.02 |
| Huber | 77.63 | 0.04615 | Not certified | 81.02 |
| Median | 65.04 | 0.02081 | Not certified | 81.00 |
| Static proxy | 3.22 | 0.15366 | 807 / 196 | 0.03 |

Table 2. Nominal adaptive memory metrics. BLWR exact and DCQ have zero observed wrong-cause assertions. The cause exact score includes all significant-fault frames, not only decided cases. The true-set definitions are synthetic. BLWR learns despite zero measured assimilation, but the direct engineered cancellation also gives zero twin assimilation to the point baselines. None of these is evidence of superiority under unknown real coupling.

| Method | Nominal miss 95% interval | Gradual miss 95% interval |
|---|---|---|
| BLWR exact | 5.66-5.98% | 7.40-9.05% |
| DCQ | 5.81-6.18% | 7.40-9.05% |
| BLWR broad | 15.87-16.34% | 18.53-20.83% |
| Frozen | 2.10-2.79% | 1.29-2.66% |
| Huber | 2.13-2.80% | 1.29-2.66% |
| Median | 2.21-2.88% | 1.29-2.80% |

Table 3. Percentile seed-cluster bootstrap, 1,500 replicates, deterministic bootstrap seed 43111. Frames are not independent. This describes simulation seed variability, not uncertainty over machines, fault models or real-world populations.

The gradual relative improvement is (1.8678-8.1897)/1.8678 = -338.46%, i.e. a deterioration rather than the required +25%. For cooling, BLWR exact misses 7.91% versus 1.43% Huber. Its interval-derived healthy midpoint MAE is lower, and its cause assertion accuracy is useful, but these are not substitutes for detection target or normal availability.

## Robustness and Pareto analysis

| Method | Mismatch miss % | Valid healthy/fault containment violations |
|---|---:|---|
| BLWR exact | 99.35 | 71 / 9 |
| DCQ | 98.78 | 88 / 13 |
| BLWR broad | 19.83 | 0 / 0 |
| Huber | 4.45 | Not certified |
| Frozen | 4.45 | Not certified |

Table 4. Out-of-envelope model mismatch. For the exact nominal model, some violations occur while a set still reports valid; later latching invalid does not retroactively certify or correct these. The broad model has zero observed violations and better availability under mismatch than the narrow model, but worse nominal misses, lower normal availability and no universal mismatch assurance. Budget violation also produces containment errors for the narrow methods; broad covers the simulated two-corruption condition only. Archive JSON has per-scenario and per-seed counts.

On FA and missed time, frozen and BLWR exact have different tradeoffs: frozen lowers missed time and greatly increases availability, BLWR exact eliminates observed false alarms at a cost. On healthy MAE, nominal containment, cause accuracy and decision coverage, BLWR and point baselines are not interchangeable. Cap2 matches uncapped results but no cap merge occurs: component pressure was not exercised. DCQ trades a simpler history representation for a slight increase in miss rate, with larger measured Python memory. The broad model trades fidelity and coverage for a stronger error envelope. The static proxy is a failure counterexample, not an acceptable Pareto candidate. No weighted scalar winner was selected after looking at held-out results.

## Acceptance checklist

| Requirement | Result |
|---|---|
| Healthy FA under 5% | Numerically met, but 95.71% healthy UNKNOWN undermines use |
| Identifiable assimilation under 5% | Met in 8,722 qualifying nominal twin frames; engineered sensor separation |
| Gradual missed improvement at least 25% | Failed: -338.46% vs Huber |
| Robustness to incorrect physics | Failed for narrow model; broad model conditionally robust, inferior misses |
| Meaningful learning coverage | 65.25% contraction for exact, but poor diagnostic availability |
| Protected-memory guarantee under valid assumptions | 0 observed nominal violations, conditional theorem |
| Improved memory efficiency | Not demonstrated; no exercised cap merge, higher host cost than point methods |
| Reliable unseen-context behavior | Not tested; only known context recurrence |
| Strong matched original-method superiority | Not established; dependency/integration gap |

# Mathematical verification and adversarial examples

Exact arithmetic tests included 160 randomized linear box radius comparisons against vertex enumeration, 1,000 small-lattice reachability checks against exhaustive enumeration including outer cap/quorum checks, 220 common-history separation checks with exhaustive small cases, and 500 local gap-loss fixtures. Three explicit counterexamples are checked in the primary verification script. After the preregistered pilot, a separate supplementary check tested the quorum diameter bound on 1,000 randomized interval configurations, 2,501 integer triangle inequality cases, a 56-set encoding example and an intersection-amplification example. These tests passed; they are mathematical verification, not benchmark gains, and did not change the held-out configuration.

Most important counterexamples: indistinguishable healthy/faulty histories, recent abrupt faults or corrupted readings, drift invalidating static references, incompatible relaxed temporal histories, and repeated coherent mismatch surviving an apparently nonempty certificate. A broad filter cannot guarantee protection against arbitrary unknown physics. An implementation that reports NORMAL from a posterior mean despite an admissible fault does not preserve the claimed certificate. A capped representation must retain a conservative outer set. An invalid memory should not be trained back to normal just because subsequent measurements look typical.

# Hardware route and measured software costs

| Method | Median us/frame | Python peak bytes |
|---|---:|---:|
| BLWR exact | 127.25 | 4,768 |
| BLWR cap 2 | 100.17 | 6,832 |
| DCQ | 94.65 | 10,272 |
| BLWR broad | 125.65 | 5,120 |
| Frozen | 0.89 | 3,008 |
| Huber | 1.09 | 3,008 |
| Median | 1.10 | 4,592 |
| Static proxy | 42.08 | 4,160 |

Table 5. Host Linux x86-64 CPython 3.12.16, three timing repetitions of the 360-frame development retention trace, preprocessing trace allocated separately. Timing includes monitor creation and stepping; tracemalloc peak measured in a separate run. Measurements vary with host load. They are not hardware latency, power, SRAM, or end-to-end sensor performance. Host Python overhead explains part of the cost, but this study has no target-board benchmark.

An illustrative fixed-cap payload for six scalar tracks, K=1, at most two intervals per level, two signed 32-bit endpoints per interval is 192 bytes (6 times 2 times 2 times 2 times 4). K=2 requires 288 bytes. A double-buffer implementation doubles endpoint storage. This excludes counters, contexts, timestamps, validity flags, sparse arrays, padding, logs and program stack; overflow-safe arithmetic and complete memory budgeting must be verified separately. Unbounded exact unions require unbounded worst-case space. DCQ can store B pairs of endpoints plus ages per track, with bounded scratch for sorted endpoint events. There is no evidence the SNN implementation would be faster or more efficient than integer comparisons.

Integer lattice arithmetic directly matches the toy model. For continuous physical values, use outward-rounded conversion of every bound, enlarge drift/noise radii for sensor quantization, prove saturation cannot exclude admissible values, use wide intermediate sums for witness products, and verify bit-exact checkpoint replay. Rounding with error q/2 for one scalar conversion needs a q/2 allowance; multiple operations require their composed outward enclosure, not an assumed single error. Implementing the same invariant on a fixed-point MCU or FPGA is a future engineering experiment. Sparse local LIF populations might emit novelty/witness-selection events; protect the reference outside their learned weights. No spiking implementation is built for this mission.

# Literature proximity and novelty matrix

The focused review uses peer-reviewed primary and review publications linked below. This is not an exhaustive patent or literature search; it does not establish novelty. Robust set-membership estimation already treats known-bounded errors, state reachability, outlier rejection and relaxed intersection. Jaulin's robust set-membership state estimation is the nearest methodological family to candidate B, and candidate A is a budget-augmented set observer/dynamic program. Viability theory and invariant sets predate this memory interpretation. Information geometry informs local sensitivity, but nonlinear global tube separation is the relevant stronger criterion here. Secure estimation already studies adversarial sparse sensor corruption and observability. Our fixed-trajectory block-erasure statement is a narrow elementary analogue, not a replacement for those results.

| Equation or result | Closest established method | Exact project difference / novelty status |
|---|---|---|
| Dynamic prediction | Viability, invariant sets, bounded-error state estimation [1-4] | Established Minkowski reachability, applied to reference memory |
| BLWR recurrence | Robust set-membership observer, dynamic programming [1,2,5] | Explicit aligned corruption-budget memory and exact scalar proof; adaptation, globally unproven novelty |
| DCQ width | q-relaxed intersection [2] | Order-statistic diameter bound for time-transported witnesses; useful derivation, priority unverified |
| Prefix drift radius | Linear support functions, WCRM | Shared increment coefficients retained, strictly tighter finite examples; potentially useful project-specific result, not established original |
| Nonlinear separation | Nonlinear observability, information geometry [6,7] | Global trajectory output tubes plus exact restricted corruption overlap; adaptation of classical distinguishability |
| Identical-history tradeoff | Identifiability, minimax indistinguishability [8] | Quantifies same-direction reference error vs assimilation, elementary lower bound |
| Clipped learning | Huber robust estimation [9] | Established point baseline, no novelty |
| Capped interval union | Outer approximation, set-membership methods [1,2] | Explicit local loss and exact-set memory lower bound; not proved novel |
| Adaptive coverage | Adaptive conformal inference [10] | Statistical long-run coverage differs from per-history hard containment |
| Continual retention | EWC [11] and replay | Neural retention objective does not certify healthy physical state |
| Sparse integer execution | Neuromorphic event processing [12] | Hardware-oriented future split, none physically measured |

WCRM's strongest theorem had stationary reference and known uncertainty bounds. BLWR extends the allowed drift and corruption cases but does not inherit unqualified protection against mismatch. Zone Learning's structured monotonic constraints may reduce uncertainty where physics justifies them; BLWR permits bounded nonmonotonicity, at a potential availability cost. Closure Learning may offer informative adaptation and faster conditional decisions, but its reported assimilation and mismatch are not independently replicated. No theoretical argument establishes strict superiority over these methods for all models.

# Integration proposal and next decisions

NeuroCore should eventually provide generic, deterministic primitives: event clock, integer interval-set operations, budget-state transitions, outward compression, checkpoint hashes, replay and an optional sparse neural witness-selection module. It should not import industrial thresholds, motor physics, diagnosis labels or control authority. MachinePulse owns sensor calibration, context identification, physical residual models, envelope contracts, witness construction, fault hypotheses, abstention and external SafetyGate policy. Adapters can expose certificate validity, set widths, support bounds and time provenance to Studio without implying certified real-world operation. Keep points and neural proposals shadow-only. Do not change EEG decoder/weights, NeuroSafe or current production repositories.

The smallest physical falsification experiment is a supervised low-power electric-drive bench with calibrated speed, load/current and temperature observations. First identify candidate independent measurement directions and noise/drift envelopes using separate commissioning data. Use at least three disjoint recording sessions, two operating loads and an externally logged context transition. Apply only a supervised safe, reversible load or cooling variation within equipment ratings; replay independent synthetic sensor corruption offline, not into hardware control. Reserve complete sessions for validation, check whether true/externally measured parameters stay inside the predicted sets, and test whether healthy and faulty tubes overlap. If the bound fails or independent directions cannot be justified, reject the applicable model. This is a falsification experiment, not certification or a full industrial accuracy study. No unsafe fault injection or automatic compensation is proposed.

Prioritized roadmap:

1. Preserve this entire independent study and failed target evidence. Await separate approval before any archive commit.
2. Audit actual drive measurement identifiability: derive nonlinear healthy/fault tubes, measurement redundancy, safe bounded change, and counterexamples against the smallest proposed instrument set.
3. Design a protected same-frame witness or a justified tighter fault dynamics bound. Re-evaluate NORMAL availability explicitly, with no post-hoc held-out tuning. Establish preregistered minimum healthy NORMAL coverage and maximum miss; reject if either fails.
4. Implement a verified matched harness around original Anchored, WCRM, Closure and Zone only once their exact compatible environments are available. Freeze model parameters, episode/session splits, measurement definitions and denominators before comparing. No new dependencies in NeuroCore until justified.
5. If an improved pilot survives, test on real recordings split by machine/run/session, then repeated safe bench sessions with independent calibration. Add new contexts by separate commissioning, not silent transfer.
6. Establish cap-pressure datasets including disjoint hypotheses, memory lower bounds, replay, overflow tests and outward quantization verification. Compare MCU/FPGA integer implementation against conventional code; measure SRAM, latency, worst-case time, and power on the same workload. Only then evaluate event-driven neural acceleration.
7. Do not assign physical control or compensation authority without separate engineering safety validation. No deployment candidate emerged here.

The strongest mathematical result for the project is the prefix-sum drift certificate together with the exact budget-labeled reachability extension and the quorum diameter bound. The most consequential discovery is negative: a formally protected reference does not by itself imply useful diagnostic availability. The exact algorithm satisfies modeled containment yet cannot normally certify the absence of an abrupt fault with a corruptible recent frame. The remaining fundamental limitation is observational indistinguishability, not insufficient model size.

# References

[1] E. Walter and H. Piet-Lahanier, "Estimation of parameter bounds from bounded-error data: a survey," Mathematics and Computers in Simulation, 1990. [DOI](https://doi.org/10.1016/0378-4754(90)90002-Z).

[2] L. Jaulin, "Robust set-membership state estimation; application to underwater robotics," Automatica, 2009. [DOI](https://doi.org/10.1016/j.automatica.2008.06.013).

[3] J.-P. Aubin, "A survey of viability theory," SIAM Journal on Control and Optimization, 1990. [DOI](https://doi.org/10.1137/0328044).

[4] F. Blanchini, "Set invariance in control," Automatica, 1999. [DOI](https://doi.org/10.1016/S0005-1098(99)00113-2).

[5] G. Belforte, B. Bona and V. Cerone, bounded-error identification, Automatica, 1990. [DOI](https://doi.org/10.1016/0005-1098(90)90005-3). See also set-membership adaptive estimation work indexed at [DOI 10.1002/rnc.5948](https://doi.org/10.1002/rnc.5948).

[6] R. Hermann and A. J. Krener, "Nonlinear controllability and observability," IEEE Transactions on Automatic Control, 1977. [DOI](https://doi.org/10.1109/TAC.1977.1101601).

[7] S. Amari, "Natural gradient works efficiently in learning," Neural Computation, 1998. [DOI](https://doi.org/10.1162/089976698300017746).

[8] H. Fawzi, P. Tabuada and S. Diggavi, "Secure estimation and control for cyber-physical systems under adversarial attacks," IEEE Transactions on Automatic Control, 2014. [DOI](https://doi.org/10.1109/TAC.2014.2303233).

[9] P. J. Huber, "Robust Estimation of a Location Parameter," Annals of Mathematical Statistics, 1964. [DOI](https://doi.org/10.1214/aoms/1177703732).

[10] I. Gibbs and E. Candès, "Adaptive conformal inference under distribution shift," NeurIPS, 2021. [Preprint](https://arxiv.org/abs/2106.00170).

[11] J. Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks," PNAS, 2017. [DOI](https://doi.org/10.1073/pnas.1611835114).

[12] M. Davies et al., "Loihi: A Neuromorphic Manycore Processor with On-Chip Learning," IEEE Micro, 2018. [IEEE](https://ieeexplore.ieee.org/document/8259423).

Project evidence: original WCRM report and verification JSON; supplied Closure and Zone reports, source archives and result JSON; [NeuroCore PR 13](https://github.com/Twadhu/NeuroCore/pull/13), [PulseTech PR 18](https://github.com/Twadhu/PulseTech/pull/18), [PulseTech PR 19](https://github.com/Twadhu/PulseTech/pull/19). The accompanying provenance manifest records the inspected input hashes. New experiment numbers are from the independent held-out JSON accompanying this report.
