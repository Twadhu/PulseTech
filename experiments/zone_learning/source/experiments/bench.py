"""Runs the supplied benchmark's own code with zone learning injected as an extra method.

The benchmark files are not edited. Its ablation loop builds ``L.ClosureMonitor`` from settings;
a setting whose ``isolation`` starts with ``zone:`` is answered by the zone monitor instead, so
schedules, seeds, labels, scoring and metric definitions are exactly the original ones.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BENCH = HERE / "benchmark/NeuroCore_Continual_Learning_Code"
sys.path[:0] = [str(HERE / "src"), str(BENCH / "experiments")]

import numpy as np  # noqa: E402

import common  # noqa: E402
import episodes  # noqa: E402
import lifetime  # noqa: E402
from closure import learner as L  # noqa: E402

from zone import classic, monitor as Z  # noqa: E402

VARIANTS: dict = {}
_original_monitor, _original_reference = L.ClosureMonitor, lifetime.reference_at


class Adapter:
    """Presents a monitor through the interface the benchmark expects."""

    def __init__(self, inner):
        self.inner = inner

    def commission(self, records, model):
        self.inner.commission(records, model)
        return self

    def score(self, records, keep=5, maintenance=None):
        stat = self.inner.score(records, keep=keep, maintenance=maintenance)

        class Result:
            ref = self.inner.ref
            refvar = np.zeros(ref.shape[:2] + (2,), np.float32)
            snap_x = np.concatenate([np.zeros(self.inner.snap.shape[:2] + (L.O0,)), self.inner.snap], -1)

        # The benchmark reads two slices, [O0:O0+7] and [W0:]; together they are the whole snapshot.
        self.results = [Result]
        return stat

    def verdict(self, row, sample):
        return self.inner.verdict(row, sample)


def make(settings=None, *args, **kwargs):
    tag = getattr(settings, "isolation", "")
    if tag.startswith("zone:"):
        kind, config = VARIANTS[tag[5:]]
        return Adapter(Z.ZoneMonitor(Z.settings_from(config)) if kind == "zone" else classic.ClassicMonitor(kind, config))
    return _original_monitor(settings, *args, **kwargs)


def reference_at(snap, phi):
    return _original_reference(snap, phi) if snap.shape[-1] < 100 else Z.reference_at(snap, phi)


def install(variants, keep_ablations=False):
    """variants: name -> (kind, config). They appear in the results as ``ablate_<name>``."""
    VARIANTS.clear()
    VARIANTS.update(variants)
    table = {name: {"isolation": f"zone:{name}"} for name in variants}
    if not keep_ablations:
        lifetime.ABLATIONS.clear()
    lifetime.ABLATIONS.update(table)
    L.ClosureMonitor = make
    lifetime.reference_at = reference_at


def config_file(path=HERE / "configs/zone.json"):
    return json.loads(Path(path).read_text())
