# Active diagnosis by witness cuts

A research prototype that decides which experiment to propose when a motor diagnosis is ambiguous, and says so when no
allowed experiment can settle it. Everything runs in simulation. Proposals are advisory and never start anything.

| Folder | Content |
|---|---|
| `src/seek` | simulator, inference, experiment menu, planner, rival policies, safety screen |
| `verify` | symbolic checks and exact rank tests, independent of `src` |
| `tests` | unit tests, including the planner against brute force |
| `experiments` | held-out studies and the analysis |
| `configs` | noise model |
| `docs` | criteria fixed in advance, reproduction guide, GitHub integration guide |
| `results` | rank table, final results, figures |

## Result in short

Targeted experiments raise exact diagnoses from about 5 % to about 90 % in simulation. The simpler greedy information rule
chooses experiments slightly better than witness cuts and is recommended for that job. Witness cuts are kept for their
certificates. `results/experimental_results.json` holds round 2, `round1_results.json` round 1, `followup.json` the follow-ups.

Start with `docs/REPRODUCE.md`.
