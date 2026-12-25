# Independent anchored-diagnosis study

Research code on a separate branch. It does not change any P7-P11 result: the only edited
existing file is `industrial/p8_2_information.py`, where `honor_context=False` (the default)
keeps the published episodes bit-for-bit and `True` corrects the load-context bug.

Requires a NeuroCore checkout containing `neurocore.anchored`. `pyproject.toml` pins an older
NeuroCore commit, so install this package with `--no-deps` or put both `src` folders on `PYTHONPATH`.

| Question | Command (from the repository root) | Stored result |
|---|---|---|
| Information and rank, oscillator | `python -m machinepulse.anchored.oscillator_information` | `reports/independent/oscillator_information.json` |
| Structural identifiability, motor | `python -m machinepulse.anchored.motor_identifiability` | `motor_identifiability.json` |
| Oscillator hold-out | `python experiments/independent/oscillator_benchmark.py --seeds 20011,...,20018 --output out.json` | `oscillator_holdout.json` |
| Motor hold-out | `python experiments/independent/motor_benchmark.py --phase holdout --seeds 30011,...,30018 --output out.json` | `motor_holdout.json` |
| Long runs, sizes, sensors, precision, absorption | `python experiments/independent/motor_extras.py --part long --output out.json` | `motor_long_normal.json`, ... |
| P11 twin checks | `python experiments/independent/p11_checks.py` with the P11 `src` first on `PYTHONPATH` | `p11_checks.json` |

All data are simulated. No hardware measurement was made.
