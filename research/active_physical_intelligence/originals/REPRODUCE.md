# Reproduction guide

Tested with Python 3.13 on Linux, four CPU cores. No network access is needed after installation.
On Windows use `python` in place of `python3` and run the lines of `experiments/heldout.sh` one by one, or use WSL.

## 1. Install

    python3 -m venv .venv
    . .venv/bin/activate            (PowerShell: .venv\Scripts\Activate.ps1)
    python3 -m pip install -r requirements.txt

## 2. Check the mathematics and the code (under a minute)

    python3 verify/symbolic.py      11 checks must pass
    python3 verify/exact_rank.py    rewrites results/exact_rank.json
    python3 -m pytest -q tests      40 tests must pass

The first call compiles the simulator, which takes some seconds.

## 3. One small run (under a minute)

    python3 experiments/run.py --seeds 5001:5002 --output results/try.json

Rows for these two machines must equal those of the full run, except for the timing fields.

## 4. Everything (about 30 minutes)

    sh experiments/heldout.sh
    python3 experiments/analyse.py
    python3 experiments/figures.py

`analyse.py` writes `results/experimental_results.json` and prints the verdict on each criterion.

Follow-ups after round 2 (corrected speed screen, dry run of the falsification test), about 10 minutes, after the full run:

    sh experiments/followup.sh

`experiments/run.py` uses the screen of rounds 1 and 2 unless `--encoder-margin 0.1` is given. The library default is 0.1.

## Determinism

Every random stream is seeded from the machine, scenario and purpose. Diagnoses, costs and plans repeat exactly on the
same library versions. Timings do not.

## Round 1

Round 1 ran before the magnet's temperature law was added. Its settings are in `configs/noise_round1.json`:

    SEEK_CONFIG=configs/noise_round1.json python3 experiments/run.py --seeds 3036 --output results/try1.json

This gives the same diagnoses as the original round 1 code on the machines I compared. Its summary is `results/round1_results.json`.

## Seeds

101 to 108 and, for round 2, 3001 to 3040 were used for development. All others in `docs/PREREGISTRATION.md` were run
once after the criteria were committed, apart from the follow-ups listed there.
