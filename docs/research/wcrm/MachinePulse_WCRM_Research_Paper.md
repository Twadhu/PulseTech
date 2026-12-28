---
title: "Witness-Certified Reference Memory"
subtitle: "MachinePulse AI 2.0 / NeuroCore • Master Research Mission 01"
author: "Independent mathematical investigation"
date: "26 December 2026"
lang: en
geometry: "a4paper,margin=24mm"
fontsize: 11pt
documentclass: article
mainfont: "DejaVu Serif"
mathfont: "Latin Modern Math"
colorlinks: true
linkcolor: "blue"
urlcolor: "blue"
toc: true
toc-depth: 2
numbersections: true
header-includes:
  - \usepackage{amsmath,amssymb,booktabs}
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhead{}
  - \fancyhead[L]{NeuroCore / MachinePulse}
  - \fancyhead[R]{Research Mission 01}
  - \fancyfoot[C]{\thepage}
---

# Abstract

Can an industrial diagnostic system update its knowledge of normal operation without learning faults as normal? This is fundamentally an identifiability problem, not merely an optimization or neural-network problem. We propose **Witness-Certified Reference Memory (WCRM)**: a set-valued, context-indexed healthy reference with updates constructed from bounded nuisance-cancelling linear witnesses. A protected commissioning reference is never overwritten; a second, versioned reference set may contract only with explicit evidence that remains valid across the plausible fault and nuisance modes. A separate adaptive learner may propose hypotheses, but cannot modify the protected reference or authorize actuation. The proposed method can learn in some faulty conditions rather than relying on the circular assumption that the current verdict is healthy. Its guarantees are conditional on true physical parameters, model remainders, fault bounds and sensor errors being contained in the declared envelope. When the healthy/fault decomposition is unidentifiable, abstention is required. We prove the witness enclosure and nested-memory invariants, characterize convergence and limits, derive a fixed-point-safe enclosure, and propose a seed-separated evaluation. Exact rational algebra tests are supplied; no diagnostic benchmark, physical motor, hardware efficiency, or superiority over published or supplied methods has been established. The contribution is a candidate research design, not a confirmed novel invention or a product safety claim.

**Research decision:** build a small statistical reference implementation first, preserve the existing independent SafetyGate, and do not port the algorithm to hardware or integrate it into production until fault-model coverage and predictive utility are independently demonstrated.

# Evidence audit and repository status

## Supplied research package

The four requested files were located in the user's saved files and materialized into `incoming/continual_learning/`. The standalone JSON and integration guide are byte-identical to their copies in the ZIP. ZIP integrity passed; all 40 manifest entries matched SHA-256. This verifies integrity, not scientific validity. The PDF was read as supplied; equations were cross-checked against the archived implementation where available. No benchmark was rerun. The available Python environment lacks Numba and pytest; no dependency was installed for this mission. The initial compatibility failure remains a genuine blocker.

| Input | SHA-256 (first 16 hex digits) |
|:--|:--|
| Code ZIP | 7a8a2bbd7f8e807a |
| Results JSON | 0137fa5c97eef849 |
| Integration guide | 1a98e5d808b15fe3 |
| Research PDF | fe5b024cb540a891 |

Full hashes are provided in Appendix A. Input names are normalized locally; the original archive was not altered.

## What the supplied method actually does

The closure learner extends an anchored motor observer with a slow and a fast EKF, each tracking approximately 30 states. A bounded healthy context map and its context features are estimated alongside fault multipliers, using process/measurement models, maintenance information, confidence/discrepancy tests, and recovery logic. The two time scales make healthy adaptation and rapid detection distinguishable under some modeled conditions, but their measurement columns can be identical or nearly collinear. A difference between two model estimates is not evidence that the healthy/fault decomposition is identifiable. The method's reliance on recurrence and on a persistent fault versus a time-invariant healthy map is clear; speed and housing temperature can also be affected by faults, so treating their values as healthy context descriptors without causal qualification is risky.

Reported results (all simulated, not independently reproduced here):

| Measure | Frozen | Closure | Interpretation |
|:--|--:|--:|:--|
| Lifetime healthy false alarms | not used here | 1.30% | matched lifetime study |
| Fault-episode missed time | 17.55% | 13.07% | time fraction, not event recall |
| Exact verdicts / 600 | 441 | 447 | +6 |
| Correct ambiguous verdicts | 151 | 145 | exact and ambiguous separate |
| Wrong verdicts | 2 | 3 | target of 2 not met |
| Undecided verdicts | 6 | 5 | not proof of safe behavior |
| Gradual missed-time reduction | reference | 19.8% | target 25% not met |
| Cooling latency (s) | 458 | 360 | 21.4% reduction; 25% and 357 s targets not met |
| Cooling assimilation | reference | 2.20% | not a universal bound |
| Mismatch healthy FA | not used here | 10.9% | pronounced distribution sensitivity |

The reported 600 fault episodes and 320 healthy episodes were across 40 simulated machines, eight seeds 60011 through 60018. Lifetime and separately reset healthy-episode false alarm denominators differ; do not substitute one for the other. The report documents approximately 4.7 hours per simulated lifetime (14 twenty-minute sessions), 82% peak assimilation during a long-stay abrupt fault, 100% miss in a cold-only fault from the first visit, and 69% false alarms for unreported run-in. Earlier commissioning and episode physics were inconsistent; round-one episode results are invalid. The source also reports a mismatch study with new hidden effects and additional missing data. These failure modes motivate an identifiability test and a protected memory, not another threshold tune.

Resource estimates were calculated rather than measured: 4,040 persistent bytes, 1,308 temporary bytes, about 24,480 arithmetic operations/sec on average and 297,428 worst-case. A float32-storage test used float64 scalar intermediates and reported identical decisions on 67,200 samples. It is not a fixed-point implementation. Neither spiking implementation of closure learning nor physical validation was supplied.

## Read-only architecture inspection

GitHub repositories were inspected by commit/tree and targeted file reads, not modified:

- [NeuroCore](https://github.com/Twadhu/NeuroCore): `main` at `08a0e21e0eff3221b864f6e73e69c76575ec2b7d`, README only at the inspected tree. [PR 13](https://github.com/Twadhu/NeuroCore/pull/13), head `ef444a1d25f5911923c93a3e8bfa922c6b21eca3`, contains `src/neurocore/anchored.py`, `FaultSpace`, `diagnose`, `AnchoredFilter`, and the native persistent-runtime architecture. The runtime interface includes entity/context identity, processing, events, reward, reset and checkpointing. The anchored frozen source matched the supplied archived source.
- [PulseTech](https://github.com/Twadhu/PulseTech): `main` at `959cd0765c5ced600812b57c1acd73ba93d42585`, README only at the inspected tree. [PR 18](https://github.com/Twadhu/PulseTech/pull/18), head `05867a1a615395f05848e00980de66f5bd014259`, contains motor plant, monitor and statistical baselines under `src/machinepulse/anchored/`. Frozen motor plant matched the archived source; the motor monitor differs in import routing. The declared NeuroCore pin still points to the earlier P4 commit `aa4f16539778e7483a8fd8e8056a1aa3f99264e6`, not the anchored branch. [PR 19](https://github.com/Twadhu/PulseTech/pull/19) is a separate P11 physics-correction branch (head `a670b9da9eb8ad3d1a977cea0bd6ffad4a20c3f2`); do not silently combine protocols.
- [NeuroSafe](https://github.com/Twadhu/neurosafe-safetygate): inspected merged main `c2ee417b2f8ab8ccd947071215d9a1b6bd770726`. No modifications, no weight transfers, no new dependency.

The open anchored PRs are evidence of available research code, not installed modules or a merged integration. The selected environment previously failed imports of both `neurocore.anchored` and `machinepulse.anchored`. The guide requires stopping there. The separate earlier anchored study reported 443 exact, 152 correct ambiguous, 3 wrong and 2 undecided out of 600 fault episodes and 17.4% missed sample time; those are not the closure study's frozen reference values and must not be mixed. A previous 64-neuron/128-synapse integer feasibility pilot had 3,848 bytes versus 16,384 dense float bytes but only 56.443% spike agreement. Earlier tiny CWRU pilot accuracy also favored a simple centroid; it does not establish population generalization. These are read-only historical observations. We do not infer that neural computation automatically outperforms statistics.

# Scientific question and four mathematical directions

Observe an electric drive during normal load variation, wear, faults and maintenance. We seek a causal algorithm that distinguishes context change from damage, learns from repeated operating regimes, controls false alarms and missed detections, quantifies uncertainty, and preserves evidence under long deployments.

The fundamental obstacle is observational equivalence. If two admissible physical systems generate the same measured history, no algorithm can reliably decide which one is healthy. More network depth, more tuning, or an adaptive threshold does not create missing information.

| Direction | Mathematical object | Strength | Principal limitation |
|:--|:--|:--|:--|
| Nonlinear dynamics | $x^+=F(x,u,\theta,f)$; observers, residuals | physical interpretability; transient evidence | mismatch, non-observability, expensive nonlinear filtering |
| Bayesian latent state | $p(x,\theta,f,m\mid y_{1:t})$; switching filters | probabilistic uncertainty and competing hypotheses | wrong priors/models can confidently assimilate damage; particles costly |
| Constrained online optimization | projected or set-membership updates | explicit feasible domain, bounded contamination | constraints only as valid as the envelope; worst-case conservatism |
| Sequential/event statistics | change points, CUSUM, e-processes | timely detection and sparse scheduling | detects distribution change, not physical cause |
| Local spiking adaptation | LIF events, bounded local updates | potential hardware sparsity, fast temporal features | rewards/labels do not identify causes; no proven accuracy advantage |

**Nonlinear observer.** For a differentiable model, a robust observer propagates $\hat x^+=F(\hat x,u,\hat\theta,\hat f)+K(y-h(\hat x))$. Residuals are physically informative but a parameter fit may explain a fault through the wrong healthy coefficient. Lyapunov stability of the state observer alone proves neither fault identifiability nor safe parameter adaptation.

**Bayesian switching.** Assuming dynamics and transition kernels, update
$$
p_t(s) \propto p(y_t\mid s)\int p(s\mid s')p_{t-1}(s')ds',
\qquad s=(x,\theta,f,m).
$$
The healthy and faulty regimes are explicitly represented. A MAP hypothesis can nevertheless discard the true regime if priors, process noise, or the physics are misspecified. Maintain Bayesian posteriors as optional shadow evidence. They must not shrink the protected reference without a separate justified coverage argument.

**Constrained optimization.** Online least squares subject to $\theta\in H$, $f\in F$ can be represented as
$$
\min_{\theta,f}\sum_{i\le t}\ell(y_i-h_i(\theta,f))
 +\lambda_\theta\operatorname{TV}(\theta)+\lambda_f\operatorname{TV}(f).
$$
Even a strictly convex regularized objective picks a solution from an ambiguous decomposition; its numerical convergence is not physical correctness. Set-membership estimation [1, 3, 4] avoids that false inference. The proposed mechanism uses a sparse dual certificate for individual quantities rather than solving a large nonlinear optimization per sample.

**Event-based statistics.** Bayesian online change-point detection [5] infers run-length distribution; CUSUM accumulates departures from a reference; time-uniform bounds [7] can control false alarms under a suitable stochastic null. A change point may be a load shift, ventilation change, sensor degradation or true bearing wear. Event detection is supportive, not the reference-writing authority.

**Selection:** combine physical residual construction, bounded-set reference memory, explicit competing fault modes and optional sequential evidence. Use neural components only for representation, local life-cycle state and event scheduling where their value is measured. This is not the closure method under a new name: it does not fit parallel adaptive time-scale EKFs or trust healthy verdicts to label training data. It makes reference contraction a falsifiable certificate checked against all admissible modes. Prior art includes parity relations [2], set-membership fault diagnosis and constrained estimation [1, 3, 4]; exact novelty and patentability are not established. The proposed combination and witness-update policy are the research hypothesis.

# Mathematical model and explicit states

Time is discretized at $t_k=k\Delta$. Use separate machine identity $e$ and maintenance epoch $b$. The primary model is electric-drive physics, not arbitrary machine intelligence. As a proposed model family (not a claim of the current simulator's exact model):
$$
\begin{aligned}
L\dot i &= V-R(T)i-k_e\omega,\\
J\dot\omega &= k_t i-\tau_L-b_v\omega-\tau_c\mathrm{sgn}(\omega),\\
C_w\dot T_w &= i^2 R(T_w)-g_{wh}(T_w-T_h)+P_{\mathrm{loss}},\\
C_h\dot T_h &= g_{wh}(T_w-T_h)-g_{ha}(T_h-T_a).
\end{aligned}
$$
For example $R(T_w)=R_0[1+\alpha(T_w-T_0)]$ in its calibrated temperature range. $g_{ha}$ depends on airflow; the measurement equation includes bias, scale, missingness and timing uncertainty. Normalize all physical quantities with fixed commissioning scale factors and retain units in logs. No negative resistance or impossible temperatures are admitted. Use positive fault multiplier or log-multiplier coordinates as physically appropriate, and monotonic degradation only when supported. The existing motor fault names are resistance, magnet, friction, cooling, current sensor, speed sensor, temperature sensor. Each fault is represented with predeclared sign, range, rate, onset and context-modulation bounds, not necessarily a single constant additive fault.

## Eight explicit state objects

| Object | Symbol and operational meaning |
|:--|:--|
| Machine state | $x_k=(i,\omega,T_w,T_h,\dots)$, physical dynamic state with observer enclosure |
| Operating context | $c_k=(u_k,d_k)$; commanded voltage/speed, independently measured load, ambient temperature, airflow, operating regime; timestamps and provenance |
| Healthy reference | immutable anchor $H^0_{e,b}$ and protected feasible box $H_{e,b,k}$ for coefficients $\theta$ of a finite basis $\phi(c)$ |
| Fault state | $f_k\in\mathbb R^q$ plus mode $m$, bounded increments, abrupt jumps and interactions |
| Uncertainty state | $U_k=(X_k,H_k,F_k,\mathcal M_k,\epsilon_k,\Gamma_k)$, state/parameter enclosures, model modes, error budget and support flags |
| Learning state | $L_k=(\tilde\theta_k,\mathcal W_k,\ell_k,\text{provenance})$; shadow estimate, candidate witnesses, leak budget and valid evidence |
| Memory state | $\mathsf M_k=(e,b,H^0,H_k,\mathcal C_k,\text{archive},\text{version})$ |
| Decision state | $D_k=(\text{verdict},\text{cause set},\text{range},\text{confidence flag},\text{reason},\text{timestamp})$ |

The context is not equivalent to all sensor readings. A measured speed or housing rise downstream of a fault belongs in $x_k$ or an uncertain regressor, unless a causal intervention/measurement justifies its use as known context. An external load command may differ from actual load; incorrect assumptions about it must become nuisance bounds or invalidate the model. A context map must have fixed finite dimension $p$, normalized supported domain $\mathcal C$, and explicit coverage metadata. Healthy reference components that are not identifiable remain wide.

## Window residual model

For a window ending at $k$, construct residual rows from an independently calibrated physical model/observer. For mode $m$:
$$
y_k=A_{k,m}\theta+B_{k,m}z_{k,m}+e_{k,m}
=M_{k,m}v_{k,m}+e_{k,m},\quad v=(\theta,z).
$$
$y$ is a stacked residual observation, not a simulated ground-truth label. $A$ contains context basis and physical sensitivities. $B$ contains nuisance sensitivities, including initial fault $f_0$, increments $d_s$, load uncertainty, sensor bias and possible fault-context interactions. The model family includes normal, smooth bounded change, bounded abrupt jump and context-dependent faults (possibly simultaneous). A mode may be excluded only by known physical evidence or a certified infeasibility test. It is not excluded because a classifier predicts a different mode. Windows that include authenticated maintenance are split at the epoch boundary.

For example, with $f_j=f_0+\sum_{s=1}^{j}d_s$, the j-th block is
$$
y_j=A_j\theta+D_j f_0+
 \sum_{s=1}^{j}D_jd_s+N_j\xi+e_j.
$$
Independent componentwise boxes are conservative outer bounds of more structured sets. Let $v\in[\mu-r,\mu+r]$, $|e_i|\le\epsilon_i$. The $\theta$ portion comes from the pre-update protected reference; nuisance bounds come from declared physics, not the shadow learner. Exact linearity is not required: if the model remainder in row i has Hessian norm bounded by $L_i$ along the full segment, add $L_i\|\delta v\|^2/2$ to the error envelope. Add calibrated sensor error, observer error, timestamp uncertainty, missing-channel effects and uncertain regressors explicitly. If a reliable bound cannot be obtained for a sample, it supplies no certificate; do not replace missing channels with zeros. Correlated noise need not be independent for a hard interval bound, but the bound must hold jointly.

# Witness-Certified Reference Memory (WCRM)

## The core certificate

Let $a$ be a target linear functional (e.g. a healthy coefficient, a context-specific predicted healthy residual, or current fault component). Select any real coefficient vector $\lambda$ over available residual rows. Define
$$
\begin{aligned}
m_a(\lambda) &= a^T\mu+\lambda^T(y-M\mu),\\
R_a(\lambda)&=
 \sum_i\epsilon_i|\lambda_i|
 +\sum_jr_j|a_j-(M^T\lambda)_j|,\\
I_a(\lambda)&=[m_a-R_a,m_a+R_a].
\end{aligned}
$$

**Theorem 1 (sound witness enclosure).** If $v$ is in its declared box and the window model and error bounds hold, then $a^Tv\in I_a(\lambda)$ for every finite $\lambda$.

**Proof.** Substitution yields
$$
a^Tv-m_a=(a-M^T\lambda)^T(v-\mu)-\lambda^Te.
$$
Using $|v_j-\mu_j|\le r_j$ and $|e_i|\le\epsilon_i$, the triangle inequality yields $|a^Tv-m_a|\le R_a$. This holds pointwise for any selected witness, and therefore for a data-dependent witness under the same simultaneous deterministic bounds. No independence or Gaussian noise assumption is used. $\square$

For a healthy target $a=(a_\theta,0)$, decompose its radius into
$$
R=\epsilon^T|\lambda|
+r_\theta^T|a_\theta-A^T\lambda|
+r_z^T|B^T\lambda|.
$$
The three terms are noise, unresolved healthy direction, and nuisance leakage $\ell=r_z^T|B^T\lambda|$, respectively.
If $A^T\lambda=a_\theta$ and $B^T\lambda=0$, the witness exactly cancels all allowed nuisance columns. Otherwise the leakage term quantifies the worst-case contribution that the nuisance may make to the target interval. This is the key distinction: learning is authorized by a mathematical certificate, not by a low anomaly score or a slow parameter rate.

Choose witnesses by minimizing
$$
\min_{\lambda}\epsilon^T|\lambda|+r^T|a-M^T\lambda|
\quad \text{s.t. }\|\lambda\|_1\le L,\quad
r_z^T|B^T\lambda|\le \ell_{\max}.
$$
An LP uses auxiliaries $s_i\ge\pm\lambda_i$, $u_j\ge\pm[a_j-(M^T\lambda)_j]$ and, when required, $w\ge\pm B^T\lambda$. The objective is $\epsilon^Ts+r^Tu$. Bound the sum of $s$ and weighted $w$. Sparse cardinality $\|\lambda\|_0\le S$ is nonconvex; instead preselect finite supports using physics and solve the LP on each support offline or on a host. Online use a fixed finite witness bank and recompute validity/width using actual context and missingness. Zero witness returns the prior enclosure; it gives no new information. Infeasible or absent witnesses mean no certified learning, not an unbounded optimization failure.

Multiple witnesses may be intersected in each mode. For target a, define
$$
I_{m,a}=\bigcap_{\lambda\in\mathcal W_{m,a}} I_{m,a}(\lambda),\quad
J_a=\operatorname{hull}\Big(\bigcup_{m\in\mathcal M}I_{m,a}\Big).
$$
Optionally intersect each with its prior target bounds. Retain modes until proved impossible: a row outside its prior predicted range is a valid contradiction, as is a certified exact feasibility counterexample via an LP dual infeasibility certificate. A failed numerical solver or low posterior probability is not such a proof. Empty intersection of sound intervals excludes that mode under stated bounds. If no mode remains, return MODEL_INVALID and preserve all memory. A nonempty box alone does not prove joint feasibility. A practical implementation should check a feasible parameter/error witness for at least one current mode before declaring normal or committing; on the host use LP with verified residual constraints. If a low-cost device cannot establish the required plausibility, it may defer the update or verdict. A checked feasible point is not proof that the true model is in the mode family.

## Reference and memory update

Initialize with commissioning $H^0_{e,b}$, outer bounded confidence from calibrated physical evidence (not simply a training-set mean). Maintain no automatic widening or forgetting inside an epoch:
$$
\widehat H_{k+1} = H_k\cap\prod_{j=1}^{p}J_{e_j}.
$$
For component j, apply this contraction only if (i) signal integrity and required model-validity conditions hold, (ii) every retained mode has a sound interval (otherwise use that mode's full prior), (iii) each interval used for a contraction passes a predeclared nuisance leakage budget and witness normalization, and (iv) the context or direction has the required independent support. A failing target retains its old interval. An entire candidate transaction is rejected if any protected interval becomes empty or feasibility/integrity checks fail. The original commissioning anchor, previous history and source IDs remain immutable. Use endpoint intersection, not a moving average of estimated healthy states. A midpoint is only a readout of a set, never a replacement of the set.

A diagnostic label does not enter this update. Certified evidence can narrow some directions even while other directions are faulty or uncertain. Equally, a healthy classifier verdict does not permit any update on its own. Learning state $\tilde\theta$ may use an optional projected shadow step, for example
$$
\tilde\theta_{k+1}=\Pi_{H^0}
(\tilde\theta_k-\eta_k\operatorname{clip}(\nabla_\theta\ell_k,G)),
$$
but it cannot change H, remove modes, or drive an actuator. Shadow estimates can rank suggestions and propose new witnesses for future offline verification. This guard prevents learned thresholds from becoming implicit reference writes.

Reference computation in recurring contexts uses $a_\theta=\phi(c)$ (or a block selector), so the healthy prediction interval is $\min_{\theta\in H}\phi(c)^T\theta$ to $\max_{\theta\in H}\phi(c)^T\theta$. The extrema of a box are sums of sign-selected endpoints. A fixed finite context dictionary with coverage flags, count, last valid certificate time, and independent support indicators provides bounded memory. Cache evictions may remove only optional shadow estimates, not protected knowledge. In unseen or outside-calibration contexts, do not extrapolate a healthy certificate simply because the basis can produce a number. Return unsupported/unknown, obtain controlled measurements, and resume certified updates only when support conditions are met. Preserve H across recurrence; partition by machine identity and maintenance epoch. An authenticated replacement/repair creates a new epoch for affected coefficients and initializes them with new validated commissioning intervals. Unaffected copied coordinates require a justified invariance. Preserve the old reference, provenance, and alarm log. No alarm automatically clears simply because an epoch changed.

## Worked example: what can actually be learned

Consider alternating contexts A, B, A. Healthy shift $h$ occurs only in B. Fault $f_0$ is a constant offset plus increments $d_1,d_2$. Rows:
$$
y=(f_0,\ h+f_0+d_1,\ f_0+d_1+d_2)^T+e.
$$
Use $\lambda=(-1/2,1,-1/2)^T$. The constant fault cancels exactly:
$$
\lambda^Ty=h+(d_1-d_2)/2+\lambda^Te.
$$
Suppose $d_i\in[0,0.10]$ and $|e_i|\le0.01$, so nuisance leakage is $0.05$ and noise radius $0.02$. With $y=(0.08,0.30,0.13)$, center $0.195$, interval $[0.125,0.265]$. The true healthy shift is enclosed even if there is a persistent fault, provided the stated smoothness holds. If abrupt changes $d_i\in[-1,1]$ are also plausible, the valid abrupt-mode interval becomes $[-0.825,1.215]$. Taking the hull and intersecting prior $[-1,1]$ yields $[-0.825,1]$; a stricter leakage gate rejects the proposed write entirely. This loss of learning is intentional. A fault unique to context B can generate precisely the same observed shift as a healthy B map, so even this paired witness cannot distinguish it unless that fault contribution is independently bounded or another sensor/intervention adds information. The study must measure how often useful witnesses exist, not assume frequent recurrence is enough.

# Decisions, sequential evidence and prognostics

## Fault decisions before learning

Use the pre-update memory $H_k$ to form fault-target witnesses $a=(0,a_z)$ for the current $f_k$ (the target selects $f_0$ plus increments through k). Let fault intervals after combining admissible modes be $[l_j,u_j]$. Let $T_j=[-\tau_j,\tau_j]$ denote a validated normal tolerance (or a one-sided range for strictly nonnegative degradation). Thresholds are engineering tolerances, fixed during evaluation and tied to maintenance meaning, not tuned online to decrease reported alarms.

- FAULT: at least one certified interval is disjoint from $T_j$, or every surviving mode has some certified abnormal component. Mode-specific causes may differ.
- NORMAL-CONSISTENT: every relevant fault interval is a subset of $T_j$, validated context and required data are present, a current feasible window check succeeded, no unresolved alarm or model-invalid flag is active. This means consistent with the declared model, not proven physical safety.
- UNKNOWN / suspect: overlap of normal and abnormal possibilities, unsupported context, unresolved ambiguity, insufficient data, or missing evidence. Do not report a unique diagnosis.
- MODEL_INVALID: all modes contradicted, invalid calibration, numeric overflow, bad timestamps, or integrity failure. Preserve memory and report the reason.

Return exact cause only when the supported definite abnormal set is unique and all other considered causes are certified within tolerance across retained modes; otherwise provide an ambiguity set, not a forced class. A mode may describe multiple concurrent faults. Include “unmodeled cause” whenever envelope validity is doubtful. The reference baseline remains independently visible. Any experimental compensation is advisory in shadow mode and can be evaluated in simulated offline control only, never actuating real equipment. A later bounded compensation module would require independent validated constraints, hazard analysis, fail-safe design and authorization. SafetyGate remains independent; adaptive memory has no route to bypass it.

## Optional event-based detection

Let a predeclared predictable residual contrast $w_k$ cancel specified nuisance columns or be evaluated relative to an outer normal interval. For a calibrated healthy stochastic null, construct a bounded innovation $g_k\in[-1,1]$ with $\mathbb E[g_k\mid\mathcal F_{k-1}]\le0$. Predictable bets $\eta_k\in[0,1)$ give
$$
E_k=\prod_{i\le k}(1+\eta_i g_i),\qquad E_0=1.
$$
It is a nonnegative supermartingale if the conditional null is true: conditional expectation of the next factor is at most one. Ville's inequality yields $\Pr_0(\sup_k E_k\ge 1/\alpha)\le\alpha$ (apply the stopped supermartingale expectation at the first crossing and then monotone convergence). Use a fixed alpha budget across causes, two tails and any restarts; no reset without allocating budget. Do not claim this guarantee for correlated overlapping residual windows merely because the marginal average is zero. If conditional centering is unverified, use a calibrated engineering CUSUM and report empirical false alarms, not a time-uniform probability bound. Sequential alarms may request measurements, but cannot authorize reference learning or actuation. Use a log accumulator or scaled arithmetic in implementation; overflow invalidates probabilistic output.

A sparse LIF event scheduler in NeuroCore may prioritize transient anomalies (e.g. $v_i^+=\beta_i v_i+w_i^T s$, spike when $v_i\ge\vartheta_i$, subtract threshold); fixed heartbeat and mandatory acquisition continue irrespective of spikes. Neural event proposals only allocate extra diagnostic computation. No required measurement is discarded by a neuron. A learned branch stays shadow-only. Compare scheduler-disabled and simpler threshold event scheduling for energy and latency.

## Conditional fault prediction and limits

If one-sided degradation $f\ge0$ has enclosure $[l,u]$ and independently justified future rate $\dot f\in[v_-,v_+]$, with $0\le v_-\le v_+$ maintained until threshold $\tau$, then reaching $\tau$ can occur no earlier than $\max(0,(\tau-u)/v_+)$ if $v_+>0$. The latest time is bounded by $\max(0,(\tau-l)/v_-)$ only if $v_->0$; otherwise it may be infinite. If already certified above threshold, crossing is present; if $v_+=0$ and $u<\tau$, no crossing follows under that model. For intervals overlapping the threshold, distinguish possible current crossing from confirmed current crossing. Interpolate only within the model time resolution. Rate estimates from previous windows alone do not guarantee future monotonicity or remaining useful life. Report conditional reachability, not a precise failure date. Future abrupt faults are not predicted from this smooth bound.

# Full algorithm

Input: versioned calibration, immutable anchor, model family, trusted sensor stream, context records, fixed witness bank, independently specified engineering tolerances and leakage budgets.

```
for each entity e and maintenance epoch b:
    load H0, H, coverage, model/config hashes and monotonic sequence
    initialize independent anchored observer and shadow state
for each causal window W ending at time k:
    validate timestamps, units, sensor availability and epoch
    if integrity invalid: report MODEL_INVALID; no write; continue
    H_pre = snapshot(H)
    for each declared plausible physical/fault mode m:
        build y, A, sparse B, epsilon from W and calibration
        construct parameter/nuisance outer box (including H_pre)
        if no certified bound: flag mode unresolved, use full priors
        else:
            if certified infeasible: remove mode; continue
            for each healthy and current-fault target a:
                verify each finite sparse witness and its error budget
                intersect sound intervals inside this mode
                store leakage and support for healthy targets
            if sound intersection empty: remove mode
    if no admissible mode: report MODEL_INVALID; no write; continue
    compute union/hull of each target across ALL remaining modes
    evaluate required current-window feasibility/integrity checks
    calculate fault verdict, ambiguity and forecast using H_pre
    publish separate protected/anchored and shadow/advisory status
    propose coordinate intersections for supported healthy targets
    retain unchanged coordinate if any mode lacks a valid certificate
    if gates pass and transaction nonempty, feasible and version fresh:
        journal and atomically commit only the contracted coordinates
    else record reason and keep H
    update bounded shadow learner, scheduler and coverage metadata
    append ordered replay record: W id, witnesses, modes, bounds,
       validity flags, previous/new versions, verdict and config hash
```

The feasibility check is a required operational plausibility gate, but an outer box may still contain combinations that are not jointly feasible. Use exact or conservative verification of constraints for a host candidate point; when unavailable, defer the commit/normal verdict. For numerical LP infeasibility, require an independently checked dual/Farkas certificate with outward numerical bounds, not solver status alone. If unresolved modes remain, full prior intervals explicitly block false precision. Transactional state must be recoverable after power loss, duplicate records, and inconsistent context identity. Process repeated timestamps idempotently by (entity, epoch, sequence); reject future or out-of-order samples unless an explicit replay mode is used. No future data, fault truth or test labels may enter feature construction.

# Stability, identifiability and convergence

## The invariant of healthy reference memory

**Theorem 2 (conditional non-contamination).** Suppose a fixed true healthy vector $\theta^*$ lies in $H_0$ throughout an epoch. At each committed window at least one retained mode contains the true nuisance vector and satisfies the bounded residual model; only sound intervals and outer hulls are used. Then $\theta^*\in H_k$ at all k, and $H_{k+1}\subseteq H_k$. Every protected coordinate's interval width is nonincreasing.

**Proof.** Initially true by assumption. Assume $\theta^*\in H_k$. Theorem 1 gives each target's true value in every interval for the true mode. Intersection within that mode still contains it; the union hull across retained modes does too. A coordinate not updated preserves its old enclosure. The intersection with $H_k$ contains $\theta^*$, and it is a subset of $H_k$. A rejected transaction leaves $H_k$ unchanged. Apply induction. $\square$

This is a deterministic statement about containing true healthy parameters, not about diagnostic accuracy or universal fault resistance. An invalid envelope, genuinely evolving healthy coefficients within an epoch, wrongly authenticated maintenance, or silently excluding the true mode breaks the assumptions. A reference midpoint can change even though true values remain enclosed. For two independently evolved boxes both containing $\theta^*$, midpoint difference is bounded coordinatewise by half the sum of their widths. This bounds a particular readout difference, not the supplied assimilation percentage. Narrow intervals may offer useful contamination bounds; a wide conservative reference may have poor diagnostic recall.

**Corollary (memory retention).** For any fixed supported context with a fixed target $a$, the range of $a^T\theta$ over H cannot widen under a valid in-epoch update. This is retention of feasible reference knowledge, not measured neural catastrophic-forgetting accuracy. Context metadata must remain valid and the basis fixed. Memory is versioned rather than merged across changed physics.

## Convergence and identifiability

Nested closed bounded coordinate intervals have monotone endpoints and converge to a nonempty intersection under Theorem 2. For a coordinate j, if infinitely many committed valid windows have all retained mode intervals contained within a common interval of width at most $2\delta_n$, the resulting coordinate interval is at most that width. If $\delta_n\to0$, its endpoints converge to $\theta^*_j$. If each window merely contains narrow but mutually separated mode intervals, the hull may remain broad. With bounded adversarial nonvanishing noise, arbitrarily small $\delta_n$ cannot be assumed. Longer observation alone does not guarantee hard bounds shrink to zero.

An identifiability condition can be examined by projecting away nuisance columns. In the noiseless single mode linearized case, let $P$ be an orthogonal projector onto $\ker B^T$. If $PA$ has full column rank, $\theta=(PA)^+Py$ is unique. With Euclidean residual error $\|e\|_2\le E$, the estimate error is bounded by $E/\sigma_{\min}(PA)$ (operator norm of the pseudoinverse). In practice small singular values amplify noise. Exact cancellation for a particular a exists precisely when there is a solution of $A^T\lambda=a_\theta, B^T\lambda=0$; this is a row-space criterion. Verify the minimum singular value or target-specific witness radius against a predeclared excitation budget. Do not assume persistent excitation merely from motor movement.

**Impossibility proposition.** Suppose two admissible parameter/nuisance vectors $v_1,v_2$ for the same observed history have $Mv_1=Mv_2$, and differ by $\Delta=|a^T(v_1-v_2)|>0$. Any point estimator from that history has worst-case absolute target error at least $\Delta/2$. Proof: it returns the same value for both histories, and the two errors sum to at least $\Delta$ by the triangle inequality. For one healthy and one faulty world with identical observation distributions, any forced binary classifier has sum of the two conditional error probabilities equal to one. Abstention is the only way to avoid forcing one of the incompatible claims. No spiking implementation changes this observation limit.

## State observer stability is separate

For a proposed independently verified observer, assume its closed-loop error map contracts by factor $0\le\rho<1$ in a chosen norm on the validated region, and bounded perturbation (model, sensors, numerical error) is at most $d$ per step. Then
$$
\|\tilde x_k\|\le \rho^k\|\tilde x_0\|+
 d(1-\rho^k)/(1-\rho).
$$
This follows by recurrence and the geometric series. The observer's state enclosure must include this bound or a better verified one. For constant bounded perturbations the asymptotic error is at most $d/(1-\rho)$; if $\rho\ge1$, this argument provides no bound. No general contraction for nonlinear electric-drive dynamics, switching, saturation or the existing simulator is claimed. Bound observer error empirically and analytically under the exact plant/correction setup before using it as a hard envelope. The proposed dynamics are not an autonomous control law. There is no claimed closed-loop stability for software compensation.

## How it may fail

1. Healthy and faulty context maps have the same projected signature. No separable witness; abstain.
2. The real fault exceeds allowed rates or amplitudes, or occurs exactly inside a previously unseen context. If the true mode is absent, theorem does not apply.
3. Real physical healthy parameters change slowly within an epoch. A nested fixed-parameter reference must reject eventual contradictions rather than adapt them away. Require maintenance/recommissioning or a new explicitly justified healthy evolution model; this is a central open limitation.
4. Sensor bias correlated with load, unmeasured load torque, or fault-shifted temperature contaminates context. Include joint nuisance bounds or mark unsupported.
5. All fault modes are retained with large bounds, yielding enormous reference/fault intervals and excessive abstention. This is detectable failure, not a success metric.
6. Model envelope based only on training residual quantiles is statistical, not a deterministic hard bound; any probabilistic guarantee needs joint coverage with time/selection budget.
7. Numerical under-rounding, stale context, replay duplication, wrong identity, or an incorrect feasibility certificate violates operational integrity.
8. A sensor failure can erase the only informative channel. Require redundancy or controlled intervention; no graceful performance guarantee.
9. Repeated false positives and unavailable data can overwhelm an operator. Measure alert episodes and unknown time, not only sample-based FA.
10. Even correct early detection need not imply correct fault cause or useful maintenance action. No blind replacement or forceful automatic recovery.

# Hardware-oriented formulation and feasibility

## Sparse representation and arithmetic

Separate the dual witness bank (fixed or versioned offline) from the raw signal window. For increments $d_s$, coefficient in $B^T\lambda$ is $\sum_{j\ge s}D_j^T\lambda_j$. Compute a backwards suffix sum rather than materializing the full dense matrix; coefficient of $f_0$ is the total sum. Additional context-fault and bias columns are sparsely represented with explicit ranges. With $W$ samples, $d$ residual rows/sample, p healthy and q fault components, dense storage would scale with $Wd[p+qW+r]$. Store only local A/D, a bounded additional nuisance block, row timestamps and error envelopes. The memory scales with $O(Wd(p+q+r)+Wq)$, plus sparse candidate witnesses, not a dense recurrent covariance. Online evaluation per witness is bounded by $O(S(p+q+r)+Wq)$ using S nonzero residual rows and suffix accumulation; multiple targets and modes multiply this cost. Offline witness design can use an LP or rank decomposition on a host, not a mandatory edge dependency.

For fixed-point quantization, let $\tilde M,\tilde y$ be representable approximations with $|M_{ij}-\tilde M_{ij}|\le\delta_{M,ij}$, $|y_i-\tilde y_i|\le\delta_{y,i}$. Ensure centers and radii enclose true priors with outward rounding, and represent $a$ exactly (unit selectors) or add explicit $a$-rounding error. Use any representable $\tilde\lambda$; the theorem allows arbitrary coefficients. Define
$$
\tilde\epsilon_i=\epsilon_i+\delta_{y,i}+
 \sum_j\delta_{M,ij}(|\mu_j|+r_j).
$$
Then $\tilde y=\tilde Mv+\tilde e$, $|\tilde e_i|\le\tilde\epsilon_i$ by direct subtraction. Apply Theorem 1 with tilded values, adding a verified upper bound $\delta_{arith}$ for arithmetic and endpoint rounding to the radius:
$$
\tilde R=\tilde\epsilon^T|\tilde\lambda|+
 r^T|a-\tilde M^T\tilde\lambda|+\delta_{arith}.
$$
Use directed rounding or exact scaled-integer intermediate arithmetic, saturating only outward for *explicit interval endpoints* when representable; never silently saturate the internal arithmetic. Overflow or out-of-range values cause invalid status. Quantization may enlarge intervals; unchanged decisions are not promised.

## Illustrative design budget, not measurement

Assume p=12 healthy coefficients, q=7 fault variables, W=16 samples, d=4 residual rows, r=4 extra nuisance columns, up to three modes, 19 primary targets, four candidate witnesses per target/mode, S=4 nonzero rows per witness. This is a deliberately small engineering design choice. It excludes raw high-rate vibration acquisition and waveform FFT buffers; the motor monitor must provide bounded low-rate residual features. Sample and decision frequencies are independent (e.g. residual frame 10 Hz; full reference audit 1 Hz with mandatory emergency paths separate).

| RAM item | Illustrative bytes |
|:--|--:|
| 64 local rows of 23 coefficients, int16 | 2,944 |
| 64 observations + error radii, int32 | 512 |
| 16 sample timestamp/context records, 16 B each | 256 |
| A/D derived row mask and tags | 256 |
| Anchor + active + proposed H, 12 x 2 x 4 x 3 | 288 |
| Nuisance bounds, 7 x 17 + 4, int32 pairs | 984 |
| 228 sparse witnesses x 4 x (uint8 index + int16 coefficient), packed | 2,736 |
| Witness metadata, 228 x 4 B | 912 |
| Mode processing suffix scratch + coefficient scratch | 736 |
| Intervals, decision flags, small context registry, journal staging | 1,024 |
| **Illustrative subtotal** | **10,648** |

The bank could be read from flash; keep only current candidates in RAM. The three modes are processed serially, one shared geometry/row buffer; if modes require simultaneously resident distinct matrices or dynamic banks, count them separately. Stack, alignment, DMA/RTOS, raw sensor buffers, observer state, optional neural scheduler, calibration, persistent archive, firmware, and communication are additional. Do not infer a microcontroller will fit solely from this table. Log storage requires a controlled retention budget; overwrite of protected references is prohibited, telemetry may be exported. For 228 witnesses, direct local coefficient operations scale as $228\cdot[4\cdot23+16\cdot7]\approx46,512$ multiply/add-like coefficient terms per full audit, plus comparisons, abs, bounds, feasibility checks and residual computations. This is a count proxy, not CPU cycles or a worst-case latency claim. Feasibility LP can be deferred to a host; if it is absent, protected updates and normal verdicts must defer under the operational gate. Fast measurement update and independent safety path cannot be starved. Additional fault targets, finer time grids or multiple contextual interactions increase the count.

A candidate fixed-point format is signed int16 with 12 fractional bits (range about [-8,8)), for normalized coefficients and witness weights; int32 bounds and at least int64 accumulators. For instance if absolute int16 operands are at most 32767, a 64-term dot-product magnitude is at most $64\cdot32767^2<2^{36}$ before scaling. Three-factor products and sums used for remainder bounds have larger ranges; derive their exact maximum separately for each chosen format. Use checked intermediates, rescaling with outward rounding, explicit maximum conversion errors, and include division and table approximation errors. Fixed-point proof is conditional on the chosen ranges; an implementation and on-target measurements remain undone.

A later hardware experiment: compare integer and host float interval containment on all replay windows, classify width inflation, verify no certified interval becomes narrower than its conservative rounded counterpart without justification, report decision disagreements and uncertain outcomes, measure median and p99 runtime, maximum audited RAM/flash, power and energy on a named board with clock/toolchain, and confirm watchdog latency. Compare WCRM with and without LIF scheduling, and against a simple event queue. Do not optimize for neural event count independently of detection and coverage.

# Exact algebra verification completed in this mission

The supplied standalone Python script uses only the standard library and exact rational arithmetic. Run `python wcrm_verification.py`. The random generator seed is 71090; ranges and generation are in the script. It performs:

- 2,000 synthetic box-enclosure tests with randomized small matrices, errors, priors, target and witness.
- 2,000 quantized coefficient/observation/witness containment tests with an explicit enlarged error envelope using a quarter-grid.
- 500 suffix-identity tests against explicit fault-increment expansion.
- Exact A/B/A worked-example bounds and an identical-observation counterexample.

All passed when executed in this workspace. These are algebra sanity checks, not motor simulations, independence tests, clinical or physical tests, real hardware results, diagnostic accuracy, or proof that the proposed physics envelope holds. The theorem is proven above independently of sampling; the script does not implement the complete learner. The exact JSON is delivered alongside the paper. The next research action is a real executable reference learner and a locked protocol, not an announcement of improved fault detection.

# Experimental protocol and acceptance contract

## Frozen design and splits

Phase 0 must first inventory working checkouts, resolve the package pins in a separately authorized task, verify import compatibility and reproducible standalone closure rerun, then pin commits, simulator configuration, time grid, observer and data schemas. If this fails, run WCRM in a separate research directory with identical recorded inputs; no integration. A missing baseline is a blocker for comparative claims, not permission to drop it. Use the archived matched simulator as primary matched-physics experiment. Use the separate corrected-physics simulator branch as an independent transfer experiment with newly commissioned data; never commission under one plant and evaluate under another in a nominal split. Publish generator and configuration hashes, frame schema, unit scales, seed table, calibration and scoring scripts and per-episode logs. Run baselines on exactly the same observations, sensor masks, timestamps, maintenance signals and initial commissioning information. Truth is consumed solely by an offline scorer.

| Split | New seeds (inclusive) | Role |
|:--|:--|:--|
| DEV | 71001-71008 | model design, witness supports, debugging |
| CAL | 72001-72008 | threshold, bound and budget calibration |
| LOCKED | 73001-73020 | final matched comparison |
| MISMATCH | 74001-74008 | independent altered physics and sensor stress |
| LONG | 75001-75008 | persistent 7-day simulated stream |

Illustrative prospective experiment: 5 independent machine identities/seed, one held-out identity family per machine, 15 fault and 8 healthy episodes each (locked: 100 machines, 1,500 fault and 800 healthy episodes); record 14 continuous 1,200-s sessions per machine for lifetime; also continuous 7-day stress streams with real elapsed-time semantics and gaps, not replicated identical windows. All window sizes, episode exclusions and exact fault magnitudes must be preregistered before locked runs. Match archived fault families and units where meaningful. Plan separately reported matched re-execution on historical seeds for reproducibility only; the earlier invalid round-one seeds and previous tuning seeds are not an independent final test.

Commissioning for test machines uses only pre-fault authorized healthy data, disjoint in time from scoring; do not fit global model or feature transform on held-out machine/test windows. Train on development machine identities, calibrate independently, freeze parameters. Online adaptation may use only past or present raw observations plus authenticated maintenance data. No hidden generator states, episode type, test labels, unobserved true load or retrospective future smoothing. Separate recording IDs, episodes, contiguous temporal blocks and machine identity across splits; for EEG, participant separation would be required, but NeuroSafe is out of scope. Record independent generator noise streams, operating schedule and fault injection seeds per machine, and align all algorithms exactly. Replays must be reproducible given the same ordered event log.

## Scenario matrix

1. Healthy stable loads, random and structured load changes, ambient/airflow transitions, startup, stopping and known operating limits.
2. Smooth wear with different rates and duty cycles, cooling loss, abrupt faults, multi-fault combinations and sensor faults.
3. A/B/A and longer recurrence, widely separated revisits and a long stay in one context; compare exactly separable and deliberately nonseparable regimes.
4. Unseen load/temperature context, hidden context-dependent fault, correlated nuisance and simultaneous healthy/fault map shifts.
5. Increased noise, missing bursts, bias, timestamp jitter, contradictory sensors, gain/physics mismatch, hidden load and model equation change.
6. Long-duration reference contamination, cold-only commissioning, unreported run-in, authenticated maintenance and incorrect maintenance indication.
7. Replay ordering, process interruption, reset, buffer saturation, invalid bounds, quantization near decision boundaries, deterministic version restoration.
8. Retention: freeze a diagnostic validation set of previously learned contexts; after continual learning replay it offline without state writes and compare both certified intervals and detection outcomes.

Define hazard-relevant magnitude, event onset, detection threshold and normal tolerance for each injected fault in the preregistration; all algorithms see equal raw input, not labels. Simulate under at least two independent physical law sets. Split uncertainty into nominal bounded, empirically calibrated statistical, and deliberately out-of-envelope cases. Evaluate soundness against hidden truth only offline. If the true healthy vector cannot be mapped into the chosen reference parameterization, label that case out-of-model and score UNKNOWN and unsafe normal separately; do not claim containment.

## Baselines and ablations

- Existing anchored MachinePulse `MotorMonitor` and supplied `AnchoredFilter`, as pinned and tested; record its diagnostics and fixed reference separately from closure.
- Exact supplied standalone closure method, frozen source hash and matched tuning. Reproduce its own documented protocol first. Keep its reported historical numbers distinct from new measurements.
- Frozen nonadaptive reference with identical physical residuals, tolerances and uncertainty envelope; also a frozen tight-threshold baseline to detect threshold-only gains.
- Residual monitor with EWMA/CUSUM, gated RLS with projected bounds, and a robust constrained set estimator (small LP or interval observer). Include a Bayesian switching or change-point comparator if implementation equivalence and resource budget permit. Declare algorithm versions and parameter selection on CAL.
- WCRM full model, no leakage gate, no cross-mode hull (unsafe ablation, simulated only), no recurrence witnesses, no sequential adjunct, no spiking scheduler, fixed/sparse witness bank versus host LP. Compare information-equivalent baselines; give all the same raw data, uncertainty and context metadata where their interface allows. No hidden advantage from larger simulator privileges.

## Metrics and scoring

- Healthy false alarm fraction $N_{\text{fault verdict, healthy}}/N_{\text{healthy samples}}$, separate lifetime and reset-episode. Also alert episodes per hour and unsafe/unknown time; do not count abstentions as normal.
- Fault missed-time fraction: number of scored fault samples not flagged FAULT divided by total fault samples, counting UNKNOWN, MODEL_INVALID and NORMAL-CONSISTENT as missed. Report onset-to-hazard and post-hazard separately; use same mask for all.
- Event recall and detection delay: first valid alarm after onset, with undetected events treated as right-censored at end of episode; report recall and restricted mean detection latency over a fixed horizon, plus detected-only median separately for historical comparability. Never omit missed events from primary latency.
- Exact cause, correct ambiguity, wrong cause, undecided: exact set equality, true cause subset of non-singleton returned set (report cardinality), exclusion of actual cause, and no actionable candidate. Predefine final per-episode verdict aggregation and maintain counts for each fault family and concurrent cause. Include false unique cause when unmodeled.
- Coverage: determinate verdict fraction, supported context fraction, valid certificate/write rate, width reduction and per-target leakage radius. A method that abstains all the time is not successful.
- Assimilation: reproduce supplied definition to compare historical numbers; additionally define paired readout shift across healthy/fault twins with identical physical healthy parameters and operating schedules, $\|\hat h^{\mathrm{fault}}-\hat h^{\mathrm{healthy}}\|/\max(\|\Delta y_{\mathrm{fault}}\|,\delta)$ with fixed $\delta$; report absolute shifts, peaks and percentiles. Separate identifiable and impossible groups. Avoid interpreting ratio with near-zero denominator.
- Containment violations: fraction of declared-in-envelope windows with true target outside a supposedly certified interval; log every counterexample. Test fault and healthy targets, rounding and memory. Track envelope-invalid rate independently, otherwise rejecting hard cases can inflate containment.
- Retention: prior-context reference width and balanced diagnostic accuracy before/after continual learning; report changes and archived epoch consistency.
- Bounded resource use: peak RAM, fixed-point overflow/invalid count, compute/latency estimates until real board measurements exist; end-to-end timestamp and deadline misses. Real hardware claims require measurements.

Report per-machine macro averages, pooled micro rates, per-seed dispersion and per-scenario worst cases. Paired resampling must use independent seed clusters and machines nested within seeds, not overlapping samples as independent replicates. Report uncertainty intervals, seeds and exact denominator. For binary proportions with zero observed errors, report upper interval, not “zero risk.” Use two-sided 95% intervals descriptively and predeclare one-sided paired bounds for decisions. Apply intersection-union logic for a simultaneous pass of all required criteria; if selecting claims across many exploratory metrics, adjust for multiplicity. Freeze scoring before results; no retune on locked data.

## Proposed acceptance gates (not achieved)

Numerical values below are proposed targets for review and preregistration, not inferred from WCRM theory or measured. The user and mentors should approve them. Historical Claude targets remain explicitly separate.

| Gate | Proposed pass condition |
|:--|:--|
| Soundness | 0 verified in-envelope witness/reference containment violations; zero unauthorized reference writes, exact deterministic replay; invalid cases never reported as certified normal solely by adaptive logic |
| Matched healthy FA | point estimate at most 2%; upper one-sided paired CI for excess vs closure at most +0.5 percentage points |
| Mismatch healthy FA | point estimate at most 5%, report unknown rate and missed time in same group |
| Missed time | at least 25% relative reduction vs matched frozen baseline; not worse than closure by more than +1 percentage point (upper paired one-sided CI) |
| Gradual degradation | at least 25% relative matched frozen reduction; report every fault family |
| Cooling latency | at most 75% of frozen restricted latency, and historical comparable target 357 s only on original timing protocol |
| Wrong causes | no greater than closure wrong-rate point estimate; upper one-sided excess CI at most +0.5 pp; keep historical 2/600 target on historical protocol only |
| Coverage | determinate lifetime and fault coverage not more than 5 pp below closure; valid supported-context update coverage at least 50% of prespecified identifiable opportunities |
| Assimilation | peak paired shift ratio at most 5% in identifiable, nontrivial-denominator scenarios; publish failure cases without censoring |
| Retention | no protected reference width regression inside an epoch; prior-context diagnostic accuracy loss at most 2 pp |
| Edge readiness | all range/overflow and quantization containment tests pass; on-board latency, RAM, flash and energy measured against board-specific budgets after authorization |

A high false-alarm reduction with higher unknown/missed fraction fails. A method that passes algebra tests but fails diagnostic metrics stays a research candidate. A method that meets nominal metrics but fails mismatch or retention does not become authoritative. If the proposed absolute gates are infeasible, report failure and justify a future preregistered revision without reusing the locked test set. The thresholds are deliberately ambitious; we do not anticipate or claim a pass.

# Integration proposals, no changes authorized

## NeuroCore: domain-neutral modules

Keep NeuroCore reusable. Introduce only after reference evaluation a small generic witness/interval kernel, e.g. `neurocore/verified_memory.py` (proposed name, not existing API):

- immutable interval types, finite sparse witness records, outward bounds, versioned checkpoint and integrity validation;
- `evaluate_witness(target, rows, prior, error, lambda)` returns interval and separate error/leakage terms;
- `intersect_transaction(entity_id, epoch, version, intervals, proof_metadata)` performs atomic contraction; actual authorization is an application responsibility;
- deterministic `SpikeEvent` scheduling and persistent LIF features remain the existing separate runtime; optional hardware backend shares fixed-point kernels but not motor meaning;
- no motor model, fault names, context classification, medical/EEG weights, control commands or implicit global reference in this package.

Validate public types, timestamps, sparse coefficient layout, range semantics, deterministic replay, unknown propagation and backward checkpoint compatibility. Generic tests use exact rational examples, interval extrema, malformed arrays, overflow, aliases, parallel races and version conflicts. Existing runtime and anchored APIs are not refactored merely to accommodate the experiment. Keep optional host LP/SciPy development-only, not a mandatory runtime dependency. The separate source package remains standalone until compatibility checks pass. Pin exact tested dependency commit and record Git SHAs. Review against the already open PRs rather than merging them automatically.

## MachinePulse: industrial domain logic

Proposed `machinepulse/research/wcrm/` for isolated prototype: residual builder, motor model adapters, context provenance and support tracker, explicit mode family, calibration and error envelopes, target construction, witness policy, diagnostic scoring and independent comparator. Begin as offline replay of immutable logs then shadow mode through MachinePulse Studio. MachinePulse Edge eventually executes verified compact interval kernels and mandatory data acquisition if hardware tests justify it. Studio displays protected bounds, mode ambiguity, reason for abstention, leakage, evidence age, anchored/experimental verdicts in distinct fields, and commissioning epoch. It exports per-run CSV/JSON and configuration hashes; simulated and physical telemetry must be labeled separately.

Keep the existing anchored path and SafetyGate unmodified and authoritative. Do not feed shadow estimates into actuator commands, thresholds or independent safety checks. Future compensation must be a separate, safety-reviewed project with explicit operational constraints and controlled tests. Gazebo or motor simulation may provide test trajectories, but not motor or hardware validation. The shared mechanism is reusable, not the EEG weights. NeuroSafe remains completely untouched.

## Merge and deployment gate

(1) Isolated import smoke test on pinned environment; (2) exact baseline reproduction; (3) verified data contract and no truth leakage; (4) complete dev/calibration and locked reports; (5) review unresolved counterexamples; (6) only then request explicit authorization for branch/PR modifications; (7) shadow integration and side-by-side replay; (8) hardware-specific verification; (9) separate physical validation and safety assessment. This mission completed read-only investigation and a standalone mathematical design, not any of these implementation gates.

# Prioritized roadmap and research decision

| Priority | Deliverable | Exit criterion |
|:--|:--|:--|
| P0 | Reproducibility lock | exact commits/dependencies; closure import and baseline re-run or documented standalone blocker |
| P1 | Physical specification and identifiability atlas | calibrated ranges, causal contexts, model modes, projected rank/width plots; identify unresolvable cases |
| P2 | Reference implementation | pure deterministic floating/interval version; exact tests and independent feasibility verifier; no repo edits until approval |
| P3 | Development experiments | matched raw streams, no truth leakage, test witness availability, baseline comparison, failure logs |
| P4 | Calibration freeze and locked evaluation | complete preregistered metrics, uncertainty, ablations, mismatch and long-duration runs |
| P5 | Edge kernel feasibility | quantization proof, executable integer implementation, measured resource profile and scheduler ablation |
| P6 | Shadow product integration | independent SafetyGate, Studio evidence, versioned logs, no actuation |
| P7 | Physical bench study | controlled loads/faults supervised by lab, independent calibration and safety procedure; no industrial deployment claim |

Order P1 and P2 ahead of complex spiking development. A cheap identifiable contrast may be more scientifically useful than a neural architecture whose learning rule has no access to the missing information. Conversely, if the atlas shows near-zero witness coverage, invest in independent load sensing, measured airflow, planned safe interventions or new physical features. Do not keep tuning an unidentifiable decomposition. The strongest research result could be a rigorous negative result with a reproducible explanation of which extra sensors are necessary.

**Key open research questions.** Can sufficiently tight physical bounds be calibrated without making alarms too conservative? How frequently do fault-specific modes admit short, sparse informative witnesses under real load changes? Does a healthy map stay stationary within a maintenance epoch? How should context-dependent faults be parameterized without exploding nuisance uncertainty? Can planned *safe* excitation be selected without control risk? Does the robust witness policy improve matched and mismatch missed-time, latency, and wrong-cause metrics jointly? Can a low-power edge device verify enough feasibility without a host? Does a neural scheduler offer measurable advantage over a conventional event queue? These are experiments, not resolved conclusions.

**Bottom line.** WCRM supplies a conditional mathematical invariance that the previous time-scale adaptation mechanism did not establish: reference learning only contracts an outer set that includes true healthy parameters when all declared premises hold. It is neither a proof of diagnostic superiority nor a promise of lifelong fault-free autonomy. The necessary next step is disciplined implementation and independent falsification with matched physics, not deploying the concept as safety-critical intelligence.

# References

Targeted literature review; not an exhaustive prior-art or patent search.

1. E. Walter and H. Piet-Lahanier, “Estimation of parameter bounds from bounded-error data: a survey,” *Mathematics and Computers in Simulation*, 1990. [DOI](https://doi.org/10.1016/0378-4754(90)90002-Z).
2. E. Y. Chow and A. S. Willsky, “Analytical redundancy and the design of robust failure detection systems,” *IEEE Transactions on Automatic Control*, 1984. [Author-hosted paper](https://willsky.lids.mit.edu/publ_pdfs/43_pub_IEEE.pdf).
3. Robust fault diagnosis using adaptive observers and zonotope estimation, IFAC, 2006. [DOI](https://doi.org/10.3182/20060829-4-CN-2909.00201).
4. Set-based motor fault detection, Zhang and Puig, 2021. [DOI](https://doi.org/10.1109/SysTol52990.2021.9595905); and set-membership output-error fault diagnosis, 2014, [DOI](https://doi.org/10.1002/acs.2537).
5. R. P. Adams and D. J. C. MacKay, “Bayesian Online Changepoint Detection,” 2007. [arXiv:0710.3742](https://arxiv.org/abs/0710.3742).
6. M. Zinkevich, “Online Convex Programming and Generalized Infinitesimal Gradient Ascent,” ICML, 2003. [Proceedings](https://mlanthology.org/icml/2003/zinkevich2003icml-online/).
7. S. R. Howard et al., “Time-uniform Chernoff bounds via nonnegative supermartingales,” preprint 2018, journal 2020. [arXiv:1808.03204](https://arxiv.org/abs/1808.03204).
8. Supplied NeuroCore Continual Learning Research Report, accompanying JSON, code ZIP and Integration Guide, local copy inspected 26 December 2026. Simulation findings are attributed to that package, not newly measured.
9. Twadhu research repositories and pinned PRs identified in Section 2; inspected read-only.

# Appendix A. Integrity and reproducibility record

Full SHA-256 of supplied archive: `7a8a2bbd7f8e807aca98648f200bbbc616fded8d157bf34c4d684cefc54f73ae`.

Standalone JSON: `0137fa5c97eef8499cec90faaa424a6ef1352836d4ac2e1e36b71be21c514e95`.

Integration guide: `1a98e5d808b15fe322a917f8a6406a7f7a86e79297ca356088b7dfdf8f7a0875`.

Research PDF: `fe5b024cb540a8919975f00d8007923fb5afbadbbd74888ce185d9e90b27bcef`.

Companion files: `wcrm_verification.py`, `wcrm_verification_results.json`. Execute using Python 3; no package installation or network is required. All tests are standalone algebra checks. Neither repositories, research results, external project configurations nor existing scientific artifacts were modified.
