"""Shared machinery: cached commissioning, lifetime plans, conventional reference learners."""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one process per seed; nested threads only fight

import numpy as np

from closure import learner as L
from closure import plant
from closure.frozen.motor_monitor import commission

SESSION, MACHINES, KEEP = 1200, 5, 5
FAULTS = L.FAULTS


def fleet(seed, count=MACHINES, old_physics=False, mismatch=False):
    """Machines and their commissioned model; commissioning is slow, so it is cached."""
    path = ROOT / ".cache" / f"fleet-{seed}-{count}-{int(old_physics)}{int(mismatch)}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    machines = plant.draw_machines(np.random.default_rng([seed, 1]), count, old_physics, mismatch)
    records = plant.commission_run(machines, seed, count)
    out = machines, records, commission(records)
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def fault_array(seconds, *parts):
    """parts: (name, size, start, ramp_seconds[, stop]). Sizes are relative (additive for i, T)."""
    out = np.zeros((7, seconds))
    t = np.arange(seconds)
    for name, size, start, ramp, *stop in parts:
        profile = (t >= start) * (np.clip((t - start) / ramp, 0, 1) if ramp else 1.0)
        if stop:
            profile = profile * (t < stop[0])
        out[FAULTS.index(name)] += size * profile
    return out


def tour(names):
    return [(n, SESSION) for n in names.split()]
