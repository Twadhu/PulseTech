# Scientific erratum: Mission 04 impossibility noise bounds

**Related archive:** Open-World Causal Physical Intelligence, Research Mission 05
**Related prior record:** [PulseTech PR #22](https://github.com/Twadhu/PulseTech/pull/22)
**Scope:** Research correction only. PR #22 and its original files are unchanged.

## Claim under correction

The PR #22 report's section 6.5, Theorem 7, states a lower bound of `Phi(-sqrt(S)/2)` on the error of every policy for two specified states under a finite experiment menu. Its stated conditions include Gaussian outcomes with the stated common covariance and experiment laws that do not depend on previous experiments. The report's section 16 describes a surviving witness as a lower bound on every policy's error. The archived `experiments/certificate.py` `bound()` routine computes `S` and reports `bound_nonlinear` and `bound_one_sweep` for the stated simulation noise model.

Those are conditional claims: the covariance used in the calculation must be the actual covariance required by the theorem. A covariance allowance chosen conservatively to avoid overclaiming separation is not, by itself, a lower bound on actual noise and cannot establish impossibility.

## Follow-up evidence reported in Mission 05

Section 5.5, Table 4 of the supplied Mission 05 report says four prior bound/test pairs were repeated 400 times per side. In every row, the old test's empirical error was below the stated impossibility floor:

| Motor / pair | Stated error lower bound | Reported old-test error | Real / assumed noise variance |
|---|---:|---:|---:|
| 5622, friction vs. friction + current-gain- | 36.0% | 22.6% | 0.29 |
| 5627, current-offset- vs. resistance + current-offset- | 46.0% | 44.5% | 0.33 |
| 5623, encoder-scale+ vs. resistance + encoder-scale+ | 43.5% | 38.9% | 0.22 |
| 5601, healthy vs. current-gain+ | 41.8% | 38.4% | 0.54 |

The four values and repetition counts above are transcribed from the supplied follow-up report; they were not independently rerun for this archive. The follow-up identifies model-error allowances in the covariance as appropriate for cautious separation claims but inappropriate as an assumed lower noise bound for impossibility.

## Corrected interpretation

For the four listed pairs, withdraw the reported numeric impossibility floors as evidence about the actual simulated process: their own follow-up empirical errors fall below them. The impossibility calculation requires a supported lower covariance bound `N_min`; an achievability calculation may use an upper bound `N_max`, with `N_min <= N <= N_max`. Using only an upper/cautious covariance allowance cannot certify that no permitted experiment or decision rule can do better.

This is not a proof that Theorem 7 is false when all of its assumptions, including the actual common Gaussian covariance, hold. It is a correction to applying those assumptions and numerical floors to the four reported cases. It does not invalidate every result in PR #22, establish a universal comparison, or independently assess unrelated preregistered criteria. The supplied Mission 05 evidence does not justify a broader withdrawal.

## Provenance and preservation

- PR #22's report, source code, and branch are preserved as published; this erratum is separate.
- The correction is sourced to *Open-World Causal Physical Intelligence*, section 5.5, Table 4, and the supplied `COUNTEREXAMPLES.md`/equation documentation.
- The reported follow-up values are not present as a new raw 400-per-side output in this archive. They remain author-reported results.
- The erratum does not replace either study's original report or results JSON.
