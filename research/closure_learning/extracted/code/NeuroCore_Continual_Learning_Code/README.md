# Closure learning

Continual learning of a machine's healthy behaviour without absorbing its degradation. Isolated research code, simulation only.

**Idea.** One Gaussian posterior explains each measurement as *fault + anchor + context map*. A fault may drift in time but not with context. Healthy knowledge may vary with context but not in time. Nothing gates learning: in a new context the split is uncertain, and returning to a known context settles it.

| Path | Content |
|---|---|
| `src/closure/learner.py` | The learner, the two-speed monitor, learning status, unverified-recovery latch |
| `src/closure/theory.py` | Absorption operator, safe directions, confusion floor, contamination certificate |
| `src/closure/baselines.py` | Conventional reference learners |
| `src/closure/plant.py` | Truth simulator for long lifetimes; no learner imports it |
| `src/closure/frozen/` | Unmodified copy of the previous study's monitor and simulator (one import line changed) |
| `experiments/` | Lifetime studies A to F, matched episodes, theory checks, analysis, figures |
| `configs/closure.json` | Configuration, refrozen after held-out round 1 and before round 2 (see `PROVENANCE.md`) |
| `results/` | Machine-readable results and figures |
| `requirements-tested.txt` | Exact versions used (Python 3.13) |
| `INTEGRATION_MANIFEST.json` | File list with SHA-256 and proposed destinations |

## Run

Python 3.11 or later. The commands work in PowerShell and bash. The first call compiles for about 30 seconds.

```bash
python -m pip install -e ".[dev,report]"
```

```bash
python -m pytest -q tests
```

```bash
python experiments/theory.py --output my_theory.json
```

```bash
python experiments/episodes.py --ablations --seeds 60011,60012,60013,60014,60015,60016,60017,60018 --output my_episodes.json
```

```bash
python experiments/lifetime.py --seeds 60011,60012,60013,60014,60015,60016,60017,60018 --output my_lifetime.json
```

```bash
python experiments/lifetime.py --mismatch --seeds 61011,61012,61013,61014 --output my_mismatch.json
```

```bash
python experiments/reproduce.py my_episodes.json my_lifetime.json my_mismatch.json
```

The last command compares your files with the stored results. On four cores the lifetime runs take several minutes; each worker handles one seed. The held-out seeds above are spent: use new ones after any change.
