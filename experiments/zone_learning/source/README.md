# Zone learning

Research code. Set-based continual learning for industrial monitoring: the healthy map over contexts and a growing fault
are kept as one exact set of explanations, in a small integer matrix. **Simulation evidence only.** The study recommends
against using it as the main engine. Read the report first.

| Path | Content |
|---|---|
| `src/zone/engine.py` | Zone engine. Integers, additions, minima. Knows nothing about motors |
| `src/zone/front.py` | Self-test measurements for the simulated motor, with error bounds |
| `src/zone/monitor.py` | Channels, margins, verdicts, situation labels |
| `src/zone/charts.py`, `classic.py` | Fixed limit, EWMA, CUSUM on the same measurements |
| `configs/` | Frozen settings and tuned chart limits |
| `docs/PREREGISTRATION.md` | Criteria written before the held-out runs |
| `experiments/` | All studies. `compensated.py` was added after the held-out results were known |
| `results/` | Result summaries used in the report |

## Tests (no benchmark needed)

```bash
python -m pip install -r requirements.txt
```

```bash
python -m pytest -q tests
```

## Experiments

They need the supplied benchmark, which is not included and must stay unedited. Unzip your copy of
`NeuroCore_Continual_Learning_Code.zip` so that `benchmark/NeuroCore_Continual_Learning_Code/` exists here. Then for example:

```bash
python experiments/run.py episodes --seeds 71011,71012 --output results/check.json
```

```bash
python experiments/run.py lifetime --seeds 71011 --output results/check_life.json
```

```bash
python experiments/compensated.py --seeds 71011
```

```bash
python experiments/falsify.py --seeds 71011 --studies audit,hidden
```

The first run for a seed simulates commissioning and is slower. Results are deterministic for a given seed.

Do not copy this into NeuroCore or MachinePulse. The modules that the earlier integration guide requires are missing from
the selected environment, and that guide says to stop in this case.
