# Novelty comparison matrix

"Not found" means not found in the searches of 26 December 2026. It is not a proof that nobody did it. For most sources only the abstract or
an excerpt was read, not the full paper.

| Element | Closest work found | Shared | Difference here | Status |
|---|---|---|---|---|
| Component with an open ("unknown") mode | Consistency-based diagnosis (Reiter 1987), diagnosis with behavioural modes (de Kleer, Williams 1989) | An unknown mode that constrains nothing | The open mode has a prior over smooth laws, so it can be tested and also named | adapted |
| Localising unknown faults with residuals | Jung et al.: consistency-based isolation plus one-class classifiers, neural residuals | Localisation without fault data | Active experiments; no name before every rival component is rejected | adapted |
| Localised discovery of missing physics with a significance test | LISDD, arXiv 2606.23215 (June 2026) | Finds where the physics is wrong, names a sparse term, controls false discovery | LISDD localises an operating regime from given data. Here a component is localised with chosen experiments and an anytime-valid test | closest recent precedent |
| Sparse law discovery | SINDy, discrepancy models (Ebers et al.), Bayesian-SINDy | Dictionary, complexity penalty | Used here as rival B and as the naming step inside a cleared component | known |
| Composite sequential test by mixtures | Universal inference (Wasserman et al. 2020), safe anytime-valid inference (Ramdas et al.) | The e-value itself | Classes are physical components; intersection-union claim rule | construction known, use adapted |
| Projection test fails under an adaptive planner | Group-invariant anytime-valid tests (Perez-Ortiz et al.), e-processes in reduced filtrations | Known in principle: an e-process in a coarser filtration need not be one in the full data filtration | Explicit counterexample for decoupled residuals with active diagnosis, and its size | known principle, warning for this field not found |
| Active experiment design for diagnosis | Set-based separating inputs (Raimondo, Scott et al.), Chernoff, track-and-stop | Experiments chosen to separate models | Rivals are open classes, and progress is measured by missing evidence | adapted |
| Blind spot of closed-library information gain | Design under misspecification (Tang et al. 2025; Yang et al. 2025) | Known that designs depend on the model class | Exact zero-value statement and the voltmeter example | elementary, possibly unstated |
| Coverage cap, cost bound | Neyman-Pearson, Kaufmann et al., Garivier-Kaufmann | all | Reading for the open/closed trade-off | known |
| Noise sandwich for certificates | Robust statistics | One-sided bounds in opposite directions | Corrects the previous study | correction |
| Two-witness speed bound | Analytical redundancy | Second route to the same quantity | Used to filter proposals | simple engineering |

**Possibly original, to be checked by a specialist:** the combination "component exoneration with open laws and a planner aimed at the missing evidence",
and the measured failure of decoupled residuals under adaptive experiments. No single ingredient is new.
