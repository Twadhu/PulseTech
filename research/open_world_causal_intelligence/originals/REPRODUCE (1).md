# Reproduce

Python 3.11 or newer. The commands are the same in PowerShell and bash. Run them in the unpacked folder.

```bash
python -m pip install -r requirements.txt
```
```bash
python -m pytest -q tests
```
```bash
python verify/theorems.py
```
```bash
python verify/geometry.py
```
```bash
python experiments/run.py --seeds 7001:7001 --methods falsify,closed --output results/check/one.json
```

The last command repeats one test motor (38 episodes, five to six minutes on one core). Compare its verdicts with the same seed in `results/full/a_7001.json`.
`python experiments/compare.py results/check/one.json results/full/a_7001.json` does that. Two motors were repeated this way with the final code: 380 of 380 verdicts were the same.

All final runs: `sh experiments/full.sh` (Linux, macOS or Git Bash; about two hours on 4 cores). Then `python experiments/posthoc.py` and `python experiments/summarise.py`
writes `results/open_world_causal_results.json`, and `python experiments/figures.py` draws the figures.

* `configs/preregistered.json` holds seeds, families, thresholds and criteria. It was committed before the final runs. Its two amendments record two numerical repairs.
* `experiments/dev.py` refuses held-out families.
* `src/seek` is an unchanged copy of the previous study. `src/openw` is new.
* `experiments/bound_discrepancy.py` repeats the four pairs of the earlier bound (about 5 minutes).
