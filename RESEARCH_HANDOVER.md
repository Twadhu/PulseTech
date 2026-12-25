# Research handover — independent anchored diagnosis and P11 corrections

## Status

All implementation, review documentation, verification, and draft-PR work completed for this assignment is committed and pushed. No experiments or tests are running. Nothing was merged, rebased, force-pushed, or changed in NeuroSafe. Existing PRs were not modified.

Scientific decision: **Partial advance**. Anchored-diagnosis evidence is simulation-only. No scientific novelty, field/hardware readiness, real-world diagnostic performance, complete integer arithmetic, measured energy, or control authorization is claimed.

## Branches, commits, and pull requests

| Repository | Branch | Latest commit | GitHub |
|---|---|---|---|
| NeuroCore | `research/independent-anchored-diagnosis` | `ef444a1d25f5911923c93a3e8bfa922c6b21eca3` | [Branch](https://github.com/Twadhu/NeuroCore/tree/research/independent-anchored-diagnosis), [Draft PR #13](https://github.com/Twadhu/NeuroCore/pull/13) |
| PulseTech | `research/independent-anchored-diagnosis` | Handover commit on top of `b09179bb2229ead8d31e2be70ec3409958e84d71` | [Branch](https://github.com/Twadhu/PulseTech/tree/research/independent-anchored-diagnosis), [Draft PR #18](https://github.com/Twadhu/PulseTech/pull/18) |
| PulseTech | `research/p11-physical-model-corrections` | `a670b9da9eb8ad3d1a977cea0bd6ffad4a20c3f2` | [Branch](https://github.com/Twadhu/PulseTech/tree/research/p11-physical-model-corrections), [Draft PR #19](https://github.com/Twadhu/PulseTech/pull/19) |

PulseTech PR #18 depends on NeuroCore PR #13. P11 PR #19 is intentionally separate and targets `feat/p11-physical-intelligence-lab`.

## Completed work

- Verified ZIP integrity, safe paths, all 37 manifest hashes, exact bases, supplied patches, dependencies, and credential/private-key pattern scan.
- Preserved the supplied NeuroCore implementation unchanged in commit `ef444a1d25f5911923c93a3e8bfa922c6b21eca3`.
- Preserved the supplied 35-file PulseTech implementation in commit `bb5d389a8760828acdbfbb2ae77cf4eadd66a851`.
- Reproduced motor seed `30011` and oscillator seed `20011`: zero differences at `1e-6` for motor, published-load oscillator, and corrected-load oscillator.
- Added original report/guide/results, provenance and attribution, P7–P8.3 postmortem, research index, and unified mathematical architecture/embedded pathway in commit `b09179bb2229ead8d31e2be70ec3409958e84d71`.
- Independently reproduced and corrected P11 resistance, cooling, mechanical-load, temperature-resistance, and friction-heat defects in commit `a670b9da9eb8ad3d1a977cea0bd6ffad4a20c3f2`.
- Created draft PRs #13, #18, and #19. No PR was merged.

## Tests already obtained

Do not rerun these merely to reproduce this handover.

- NeuroCore full suite: **79 passed, 1 xfailed**.
- NeuroCore focused anchored/P8.2: **11 passed, 1 xfailed**.
- PulseTech independent full suite: **91 passed, 1 skipped**.
- PulseTech focused anchored/P8.2/P8.3: **20 passed**.
- P11 full suite: **87 passed, 1 skipped**.
- P11 focused P10/P11: **18 passed**.
- Ruff: passed for NeuroCore, PulseTech, and changed P11 files.
- `pip check`: no broken requirements. Python 3.12.16; NumPy 2.5.5; SciPy 1.18.1; pytest 9.2.0; Matplotlib 3.11.2; scikit-learn 1.10.0; PyWavelets 1.8.0.
- Documentation links, aggregate JSON, hashes, and Git diff checks passed. No required dependency is missing.

## Results and artifact locations

In PulseTech `research/independent-anchored-diagnosis`:

- `docs/research/RESEARCH_INDEX.md` — start here.
- `docs/research/INDEPENDENT_RESEARCH_PROVENANCE.md` — attribution, SHA-256 values, bases, verification, and limits.
- `docs/research/P7_P8_SCIENTIFIC_POSTMORTEM.md` — defects, valid results, and scientific lessons.
- `docs/research/UNIFIED_NEUROCORE_ARCHITECTURE.md` — dual-memory mathematical design and embedded path.
- `docs/research/independent/NeuroCore_Independent_Research_Report.pdf` — original report.
- `docs/research/independent/GITHUB_INTEGRATION_GUIDE.md` — original reproduction guide.
- `reports/independent/research_results.json` — aggregate source results.
- `reports/independent/` — per-study supplied results and figures.

In P11 `research/p11-physical-model-corrections`:

- `docs/research/P11_PHYSICAL_MODEL_CORRECTIONS.md` — baseline numbers, equations, corrected results, and limitations.

Original attachments and extracted package remain in the workspace under `incoming/independent_research/`; they are not required for GitHub reproduction.

## Key reproduced findings

- Eight-seed anchored oscillator summary: novel FA `0.001 ± 0.002`; primary sample miss `0.218 ± 0.062`.
- Motor: 40 simulated machines and 600 fault episodes; 443 exact verdicts, 152 correct ambiguity sets, 3 wrong, 2 undecided. Do not call this 99.5% exact accuracy.
- Main motor pooled fault-sample miss `0.174 ± 0.009`; zero reported main-configuration FA. EWMA can match/outperform raw detection at some operating points.
- Actual oscillator trajectory load/fault/bias sensitivities are rank 3/3 with scaled condition numbers 1.42–2.88; P8.3's reduced rank-2/3 abstraction did not justify its broad additional-information conclusion for that benchmark.
- P11 corrected resistance estimates: `1.49971055616`, `1.99965675265`, `2.49967482647 Ω` for true `1.5`, `2.0`, `2.5 Ω`.
- P11 `cooling_scale=0.5` speed after correction: `11.3313388417` versus reference `11.3313442112 rad/s`; only indirect thermal coupling remains.

## Known defects and limitations

- Historical P8.2/P8.3 forced load `2.25` regardless of context. `honor_context=False` preserves old results; `True` enables corrected comparisons. The bug is real but explains little of the primary missed-fault rate.
- One-step equation-error fitting loses trajectory information; differenced independent position noise is MA(1), not independent.
- P8.3 used only three fresh seeds and p95 calibration had little transition/extended-normal margin. Its stored results remain unchanged.
- Magnet-loss/encoder-scale ambiguity remains structural without torque/current or a second speed reference.
- Motor cooling loss remains weak: miss `0.692`, median reported detection latency `476.5 s`.
- Approximately 179 healthy simulated machine-hours with zero alarms is not field evidence.
- Precision experiments quantize stored values only; Q15 failed and no complete fixed-point implementation exists.
- P11 remains a lumped simulation model. Its thermal coefficient, friction-heat efficiency, sampled `di/dt`, and acquisition filtering require physical identification.

## Unfinished / next research

No requested repository integration task remains unfinished. The following are deliberately future research, not incomplete commits:

1. Review the three draft PRs without merging historical PR chains automatically.
2. Run a preregistered low-voltage bench-motor study with calibrated current, voltage, speed, and temperature sensors, commissioned healthy references, reversible interventions, and untouched holdouts.
3. Implement the unified dual-memory proof-of-concept only after its learning/rollback contracts are frozen.
4. Build a float32 C reference, then evaluate widened fixed-point accumulators, saturation, covariance stability, and worst-case alarm bursts before MCU/FPGA claims.
5. Identify real P11 thermal parameters and replace sampled derivative estimation with an acquisition-appropriate identification method where needed.

## Exact resume instructions

1. Work in `C:\Users\My PC\OneDrive\Documents\Kimi\Workspaces\PulseTech`; do not modify NeuroSafe.
2. Inspect `git worktree list` and use:
   - `.worktrees/NeuroCore-Independent`
   - `.worktrees/PulseTech-Independent`
   - `.worktrees/PulseTech-P11-Corrections`
3. Confirm branch identities and remote agreement with `git status --short --branch` and `git rev-parse HEAD @{upstream}` in each worktree.
4. Read `docs/research/RESEARCH_INDEX.md` on PulseTech independent and `docs/research/P11_PHYSICAL_MODEL_CORRECTIONS.md` on P11.
5. Use `NeuroCore/.venv/Scripts/python.exe`; no dependency installation is currently required.
6. Keep anchored diagnosis and P11 corrections on separate branches. Never rewrite existing branches or merge PRs #5/#6. Do not overwrite stored research outputs.
7. Use the original guide and supplied verifier for reproduction. If tuning anything, spend new held-out seeds and document every difference.
8. Resume only the future research item explicitly requested by the owner; do not start broad sweeps or firmware implementation by default.
