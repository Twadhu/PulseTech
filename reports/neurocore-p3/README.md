# MachinePulse P3 experimental result

Three training/test seed pairs (1/11, 2/12, 3/13), two epochs, 360 held-out samples per seed. Both neural architectures consumed identical chronological diagnostic evidence. P3 added a four-sample entity/load history, centered signed temporal encoding, recurrent competition, and mistake-driven reward-modulated STDP. No application decision threshold was changed.

| Mean metric | Baseline | P2 | P3 |
|---|---:|---:|---:|
| Balanced accuracy | 56.33% | 46.50% | 27.07% |
| Decided diagnostic accuracy | 65.21% | 70.51% | 30.37% |
| Coverage | 48.06% | 94.35% | 100.00% |
| False-alarm rate | 29.50% | 0.00% | 65.50% |
| Missed-fault rate | 28.75% | 62.71% | 26.25% |
| Mean neural inference | — | 4.03 ms | 15.61 ms |
| Training time | — | 8.96 s | 77.91 s |

P3 reduced missed faults relative to P2 and slightly below the baseline, but this is **not an overall improvement**: false alarms, balanced accuracy, unfamiliar-condition performance, and computational cost regressed. After 20 verified unfamiliar-condition samples, mean P3 balanced accuracy changed only from 17.80% to 18.30%. Checkpoint weights restored exactly.

The result supports further representation and stability work, not deployment. Synthetic simulation labels were used only as verified feedback. All neural outputs remain shadow diagnostics and cannot authorize compensation or motion. No physical-machine accuracy or prediction claim is made.

See `metrics.json` for every seed, learning curve, p95 latency, and unfamiliar-condition false-negative rate. `comparison.png` visualizes the aggregate metrics and first-seed learning curves. `machine-temporal-session.json` is the exact neural/EMA checkpoint; application temporal deques remain process-local and are a documented persistence gap.
