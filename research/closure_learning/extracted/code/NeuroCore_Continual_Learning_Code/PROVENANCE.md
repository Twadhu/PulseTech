# Source provenance

| File | Origin |
|---|---|
| `src/closure/frozen/anchored.py` | First study, NeuroCore patch, `src/neurocore/anchored.py`, unchanged |
| `src/closure/frozen/motor_plant.py` | First study, PulseTech patch, `src/machinepulse/anchored/motor_plant.py`, unchanged |
| `src/closure/frozen/motor_monitor.py` | First study, PulseTech patch, `src/machinepulse/anchored/motor_monitor.py`; one import line changed |
| Everything else in `src/`, `experiments/`, `tests/`, `configs/` | Written for this study |
| `results/` | Produced by the scripts here. Nothing entered by hand except the cited results of the first study in `collect.py` |

The first study was based on `Twadhu/NeuroCore` commit `d4efad668c08187590be338da40b71bea06e7530` and `Twadhu/PulseTech` commit `8246085b2e4ac8978a44e77297030b1abdbf66bf`. Neither repository was changed. The deliverables of the first study were not changed.

Held-out round 1 (`results/round1_*.json`) used an earlier rule for naming causes. Its episode file also mixed two physics models and is kept only for the record. Rerunning those seeds with the present code does not reproduce those two files.

The report cites public web sources. No third-party code or data was copied.
