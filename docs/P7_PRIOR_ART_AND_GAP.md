# P7 prior art and falsifiable research gap

## Scope and claim discipline

This review covered forward models, adaptive identification, intermittent observations, event-triggered learning, continual learning, predictive coding, spiking local learning, model-based robotics, neuromorphic deployment, uncertainty calibration, and sensor-fault isolation. Twelve distinct search rounds were performed. The conclusion is deliberately narrow: **the individual P7 mechanisms are established; P7 is an engineering combination to be tested, not a claimed discovery.**

No result in this document establishes that the proposed combination is globally novel. The project-level gap is whether a specific, explicit transfer and update contract provides a useful accuracy/resource trade-off under equal-information comparisons.

## Prior-art assessment

| Round | Area and representative sources | What is already established | Consequence for P7 |
|---:|---|---|---|
| 1 | Wolpert, Miall, and Kawato, [Internal models in the cerebellum](https://pubmed.ncbi.nlm.nih.gov/21227230/) | Forward models predict action consequences, help compensate for delays, and adapt from sensory error. | Action-conditioned prediction and delay compensation are not new. |
| 2 | Brüggemann and Bitmead, [Recursive least-squares identification](https://ui.adsabs.harvard.edu/abs/arXiv:2003.07334) | Residual-error recursive estimation, forgetting, and convergence under excitation conditions are mature adaptive-identification tools. | A strong RLS control is mandatory; a linear regressor is not itself a new physical-intelligence mechanism. |
| 3 | [NLMS research](https://www.sciencedirect.com/science/article/pii/S0165168423001342) and [SysIdentPy parameter estimators](https://sysidentpy.org/user-guide/API/parameter-estimation/) | NLMS uses a normalized residual update with very small online cost; leakage and many variants exist. | P7 must compare against equally informed NLMS and count updates and operations. |
| 4 | Sinopoli et al., [Kalman filtering with intermittent observations](https://people.eecs.berkeley.edu/~jordan/papers/sinopoli-etal.pdf) | Missing measurements require explicit estimator semantics; uncertainty and correction handling matter. | Raw dropout values must not train the predictor. Zero-health corrections are disabled and uncertainty grows. |
| 5 | [Event-triggered iterative learning control](https://www.sciencedirect.com/science/article/pii/S0016003224000978) and [event-triggered control/online learning under computational delays](https://arxiv.org/html/2608.29576v1) | Event-triggered updates and their resource–performance/stability trade-offs are established. | Update gating is not novel; only measured update reduction at useful prediction quality counts. |
| 6 | [CORE and its continual-learning taxonomy](https://arxiv.org/html/2402.01348v2) | Replay, regularization, parameter isolation, and context gating are standard responses to catastrophic forgetting. | Entity/context memories are an engineering isolation choice. Retention must be measured after returning to old conditions. |
| 7 | [Dynamic predictive coding](https://pmc.ncbi.nlm.nih.gov/articles/PMC10880975/) and [multiple speech-prediction timescales](https://pmc.ncbi.nlm.nih.gov/articles/PMC6981026/) | Hierarchical prediction and fast/slow temporal representations predate P7. | Multi-timescale state is not novel. Its features must enter prediction and survive ablation. |
| 8 | Quintana et al., [ETLP: event-based three-factor local plasticity](https://iopscience.iop.org/article/10.1088/2634-4386/ad6733) and the [three-factor review](https://pmc.ncbi.nlm.nih.gov/articles/PMC12745983/) | Eligibility traces, three-factor rules, online local plasticity, and FPGA mappings are established. | A compact spiking control is required. Spiking or local learning alone is not a novelty claim. |
| 9 | [PredVLA predictive sensorimotor modeling](https://arxiv.org/html/2608.26673v2) and its predictive-coding/robotics references | Action-conditioned latent dynamics, multi-step prediction, and sensorimotor world models are active, established research directions. | P7 is a compact regressor, not a general world model. It must report recursive multi-step error separately. |
| 10 | Pedersen et al., [Neuromorphic intermediate representation](https://www.nature.com/articles/s41467-024-52259-9) and Intel's [Loihi 2/Lava brief](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/neuromorphic-computing-loihi-2-brief.pdf) | NIR, Lava, Nengo, Brian2, quantized models, and event-based deployment provide practical implementation pathways. | P7 reports state, arithmetic, precision, and mapping difficulty; energy remains unmeasured without hardware. |
| 11 | [Adaptive conformal anomaly detection](https://arxiv.org/html/2604.20122v1) and its [ICLR 2026 record](https://iclr.cc/virtual/2026/poster/10011253) | Residual normalization and online/conformal calibration are established; dependent nonstationary data require careful assumptions. | P7 reports empirical false alarms and coverage, not distribution-free guarantees. |
| 12 | [Virtual sensors and sensor-fault masking](https://www.sciencedirect.com/science/article/pii/S0967066110001231) and [fault tolerance under intermittent observations](https://dumas.ccsd.cnrs.fr/CRAN-SURFDIAG/hal-00652958) | Analytical redundancy, fault isolation, masking, and adaptive thresholds are established. | Health is an external contract input. P7 does not claim to diagnose sensor faults or distinguish every fault from a process change autonomously. |

## Practical implementation lessons

| Tool/approach | Appropriate role | Limit for this project |
|---|---|---|
| NumPy NLMS/RLS | Deterministic compact reference implementation and strong controls | Python timing is not MCU timing. |
| NumPy tanh MLP | Small conventional nonlinear baseline without a large framework | Offline Adam is not an embedded online algorithm; online and offline costs are separated. |
| Fixed NumPy LIF reservoir | Deterministic spiking baseline with a local readout | A software spike count is not measured neuromorphic energy. |
| Nengo/Brian2 | Reference simulation and dynamics validation | Neither is evidence of a completed chip deployment. |
| Lava/NIR | Potential later neuromorphic mapping | No Loihi or FPGA measurements were taken. |
| Fixed-point arithmetic | Possible MCU/FPGA implementation | Requires a later quantization/overflow study; current numerical results are float64. |

## What P6 did not establish

The immutable P6 reproduction gave balanced accuracies of 0.5129448424 on CWRU and 0.4991558880 on Paderborn. Its recording-context keys produced zero target updates and zero target surprises in the state-transfer probes. Therefore those dataset results do **not** falsify action-conditioned prediction generally. Other defects—unused medium/slow state, magnitude-dominated surprise, absolute-target rather than residual updates, and learning under zero sensor health—remain independently observable. The complete evidence is in `P6_FORENSIC_AUDIT.md`.

Passive bearing recordings also do not establish causal action effects. In P7, synthetic actions have known delayed effects; CWRU and Paderborn evaluate only normal behavior prediction, unfamiliar-condition transfer, and anomaly/fault scoring.

## Narrow falsifiable question

Under identical chronological observations, delayed action information, sensor-health masks, and normal-only training data:

> Can a shared predictor with persistent entity/context residual adapters and health-masked, event-gated residual updates reduce learning-update frequency while retaining useful one-step/multi-step prediction and old-condition performance, compared with equally informed NLMS, RLS, compact neural, and compact spiking controls?

This is a project-level engineering hypothesis, not a claim that no prior work has combined similar ideas.

### Hypotheses and rejection rules

| ID | Falsifiable hypothesis | Evidence required | Reject/redesign condition |
|---|---|---|---|
| H1 | Event gating reduces updates without a material multi-step penalty. | At most 50% of NLMS updates and competitive H8 error across seeds 1, 7, and 42. | Update reduction does not survive seeds or error becomes uncompetitive. |
| H2 | Shared/local transfer helps unseen conditions. | Full P7 outperforms `p7_no_transfer` on direct/novel and adapted/unseen splits. | Transfer ablation is equal or better. |
| H3 | Health masking protects adaptation and detection. | Full P7 outperforms `p7_no_health_mask` on relevant prediction/detection metrics. | Masking shows no useful effect or harms the primary objective. |
| H4 | Old-condition memory limits interference. | Return-to-old-condition error remains competitive after unseen adaptation. | Retention degrades materially relative to controls or pre-adaptation calibration. |
| H5 | Real normal-dynamics transfer is useful beyond synthetic data. | Separate CWRU/Paderborn normal-only experiments improve at least one meaningful prediction/detection metric over persistence without hiding trade-offs. | Results depend on leaked labels, recording overlap, or inconsistent gains are presented as general success. |

A mechanism can satisfy H1 while failing H3 or H4. The final decision must therefore be **advance**, **redesign**, or **reject**, with mixed outcomes stated explicitly rather than averaged into an unsupported success claim.

## Equal-information and evaluation contracts

1. NLMS, RLS, MLP, spiking, and P7 receive the same multi-timescale/delay feature tracker and health information. P6 remains an unchanged historical control.
2. Source training uses normal synthetic sequences or normal real recordings only. Fault/deviation labels are evaluation-only.
3. Shared parameters are fitted on declared source training transitions. Source adapters learn residual dynamics. Target adaptation, where enabled, uses only declared normal target prefixes.
4. Session identifiers reset transient state but not learned shared/adapter parameters. New contexts never erase the shared predictor.
5. Synthetic direct-generalization, adaptation, retention, and process-deviation splits are evaluated separately.
6. Multi-step rollouts start from the chronological state at the declared rollout index and consume their own predictions thereafter.
7. CWRU target RPM recordings are disjoint from source normal recordings. Paderborn K001 appears across conditions, so that experiment is condition transfer, not independent-bearing validation.
8. Energy is `not_measured`; host Python latency and analytic operation counts are not hardware energy measurements.
