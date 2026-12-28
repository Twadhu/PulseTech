# Mission 06: integration guide for GitHub Copilot

Read all of this before editing. The archive is a research package. It must not replace results or code of earlier studies.

## Rules

1. Do not modify NeuroSafe or SafetyGate. Do not connect any output of this package to an actuator or to SafetyGate as a permission. Outputs are advice for a person.
2. Do not push to, merge into, rewrite or delete existing branches. Work on a new branch and open a pull request for review.
3. Do not edit files of earlier studies. Copy the archive to a new directory; its `src/openw` and `src/seek` are frozen copies that the comparison needs.
4. Do not change numbers in `configs/` or `results/`. If a rerun differs, report it.
5. Do not describe results as physical validation, industrial readiness or a hardware measurement.

## Where it goes

| repository | path | content |
|---|---|---|
| NeuroCore | `research/mission06_temporal/` | the whole archive, unchanged |
| PulseTech (MachinePulse) | nothing now | later an adapter that calls the package; see "Adapter" |
| neurosafe-safetygate | nothing | |

## Steps

1. Create a branch, for example `research/mission06-temporal`.
2. Unpack `Mission06_Temporal_Intelligence_Code.zip` into `research/mission06_temporal/`.
3. Install the versions in `requirements.txt` in a separate environment.
4. Run, from `research/mission06_temporal/`:

```bash
python -m pytest -q tests/test_mission06.py
```

5. Reproduce one evaluation motor (about 20 minutes on one core) into a new directory and compare statements:

```bash
python experiments/run6.py 9201:9201 c main results/check
```

```bash
python experiments/compare6.py results/mission06/main_c_9201.json results/check/main_c_9201.json
```

6. Open the pull request with the text "research import, no production code changed" and the test output.

## Interfaces

```python
from tempo import investigate as V
from tempo.engine import Engine
from tempo.memory import CausalMemory

engine = Engine(anchor, noise)                       # anchor: result of commissioning
start = V.begin(machine, anchor, noise)              # first passive record; machine offers execute(e) and watched(e, watcher)
report = V.investigate(V.Planner(), machine, engine, V.menu(), start)
report["verdict"]["kind"], report["verdict"]["components"], report["verdict"]["unverified"], report["stop"]

memory = CausalMemory()                              # one per motor, persistent
r = memory.visit(context, signature)                 # signature in units of the visit scatter
memory.event("sound" | "faulty" | "repaired", context)   # only from a signed inspection record
```

`machine` in this package is a simulator. **Adapter for a real plant:** `execute(e)` must hand the experiment to a person, wait for approval and execution by the plant's own controls, and return the readings `i, V, w, Th` per bin, `Th0`, `Ta` and the tool reading.
The simulator interrupts an experiment by replaying it. A real adapter must call the watcher after every bin and forward the advice to the operator. It must not stop the motor by itself.

## Checks before any use outside research

* `CausalMemory.event` is called only from inspection records with a name and a date.
* A cold check (motor at air temperature, reference air reading) is stored for every session. Without it the advisory stop is unreliable when the housing sensor is wrong.
* The hardware overtemperature and overspeed trips exist and are independent of this software.
* `kind == "qualified"` and the list `unverified` are shown to the user. They are part of the statement.

## Common mistakes

* Treating `ambiguous` as healthy. It means that the permitted experiments did not decide.
* Feeding the memory with the statement instead of the estimate. The memory needs numbers, not labels.
* Averaging the memory's provisional layer into the commissioned anchor. That is the write that Theorem 8 forbids.
* Using the thresholds for another motor type without new declared sizes and a new commissioning run.
