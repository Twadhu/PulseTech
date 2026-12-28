# Continual learning integration guide

How closure learning could later join NeuroCore and PulseTech **without changing the anchored diagnosis code**. Nothing here has been pushed. Do not start until the results have been independently reviewed.

## 1. Status and assumptions

- This guide does not assume that the integration of the first study is finished. Check that in step 3.
- The code works today as a standalone package. It carries its own copy of the anchored monitor in `src/closure/frozen/`.
- Do not touch P11, NeuroSafe, or the existing research branches.
- All evidence is simulated. Keep the feature off by default.

## 2. What goes where

| File in the zip | Destination in `Twadhu/PulseTech` |
|---|---|
| `src/closure/learner.py` | `src/machinepulse/closure/learner.py` |
| `src/closure/theory.py` | `src/machinepulse/closure/theory.py` |
| `src/closure/baselines.py` | `src/machinepulse/closure/baselines.py` |
| `src/closure/plant.py` | `src/machinepulse/closure/plant.py` |
| `src/closure/__init__.py` | `src/machinepulse/closure/__init__.py` |
| `src/closure/frozen/` | **Do not copy** once the anchored study is integrated (step 4) |
| `experiments/*.py` | `experiments/closure/` |
| `configs/closure.json` | `experiments/closure/configs/closure.json` |
| `results/` | `experiments/closure/results/` |
| `tests/test_closure.py` | `tests/test_closure.py` |

`Twadhu/NeuroCore` needs no change. The learner uses only `neurocore.anchored`: `FaultSpace`, `diagnose` and `INSUFFICIENT`.

## 3. Compatibility check

Run this in the PulseTech environment:

```bash
python -c "from neurocore.anchored import FaultSpace, diagnose, INSUFFICIENT; from machinepulse.anchored.motor_monitor import FAULTS, ALPHA, Settings, commission; print(FAULTS)"
```

It must print the seven names in this order: resistance, magnet, friction, cooling, current_sensor, speed_sensor, temperature_sensor.

If the import fails, the first study is not integrated yet. Keep closure learning as the standalone package and stop here.

Then compare the integrated anchored files with the frozen copies. `motor_plant.py` and `anchored.py` must be identical, and `motor_monitor.py` may differ only in its import line. If anything else differs, the stored results do not apply until the regression tests in step 6 pass.

| Requirement | Value |
|---|---|
| Python | 3.11 or later |
| New dependency | `numba` 0.61 or later (add it as an optional extra named `closure`) |
| Sampling | One record per second, as in the anchored monitor |
| New measured input | `airflow`, a relative command or measurement: 0 as commissioned, 1 fan on, negative when obstructed. Use zeros if the machine has none |

## 4. Replace the frozen copies with imports

In `learner.py`:

```python
from neurocore.anchored import INSUFFICIENT, FaultSpace, diagnose
from machinepulse.anchored.motor_monitor import ALPHA, FAULTS
from machinepulse.anchored.motor_monitor import Settings as FrozenSettings
```

In `plant.py`:

```python
from machinepulse.anchored import motor_plant as old
```

In the experiments, change `ROOT` and `sys.path` in `common.py`, and import `closure` from `machinepulse`.

## 5. Interface

```python
monitor = ClosureMonitor(ClosureSettings(**config))
monitor.commission(commissioning_records, commissioned_model)   # model from the anchored commission()
statistic = monitor.score(records, maintenance=reports)         # alarm where statistic > 4
status, causes = monitor.verdict(row, sample)                   # same meaning as anchored diagnose
state = supervise(statistic[row] > 4, maintenance=samples)      # 0 healthy, 1 alarm, 2 unverified recovery
```

- `reports` holds, per machine, a list of `(second, mask)`. The mask has one Boolean per fault coordinate and names the part that was replaced.
- **Only an authenticated maintenance record may create a report.** A report is the one input that can redefine healthy. Never generate it from the monitor's own output.
- `verdict` returns every explanation that fits. Show all of them; do not pick one.
- `learning_status` returns unknown, provisional or consolidated for the current context. Pass it the standard deviation from the **fast** filter, the square root of `monitor.results[-1].refvar`, as `experiments/analysis.py` does; the slow filter is overconfident. Show it with any healthy verdict, because knowledge that is only provisional may still hold part of a fault.

`score` runs over a complete record. A live service needs a small wrapper that keeps `x`, `P`, the surprise value and the last valid samples of each filter between calls. That wrapper does not exist yet and needs its own test: chunked and complete runs must agree.

**Run it beside the anchored monitor first.** Log both and act only on the anchored result. Their alarm margins differ, so compare them on the same records.

## 6. Regression tests before review

1. All tests of the first study still pass, unchanged.
2. `tests/test_closure.py` passes. It includes the check that closure learning with the map switched off equals the frozen monitor.
3. The matched episode benchmark reproduces on one seed:

```bash
python experiments/episodes.py --ablations --seeds 60011 --output check.json
```

```bash
python experiments/reproduce.py check.json
```

4. The files of the first study show no difference against the branch you started from:

```bash
git diff --stat HEAD -- src/machinepulse/anchored
```

This must print nothing.

## 7. Before any real machine

- Check that the context features describe the machine. With healthy effects they did not describe, simulated false alarms on healthy machines rose from 1.3% to 10.9%.
- Repeat commissioning on the real machine and check that its acceptance test passes.
- Plan the operation so that it returns to a known context regularly. Without returns, a fault can stay hidden in the provisional map. See the report, section 4.
- Do not use the output to stop, start or limit a machine. Safety limits stay in NeuroSafe and in hardware.

## 8. Rollback

The package is additive. Remove `src/machinepulse/closure`, `experiments/closure`, `tests/test_closure.py` and the optional extra. No stored state of the anchored monitor changes.
