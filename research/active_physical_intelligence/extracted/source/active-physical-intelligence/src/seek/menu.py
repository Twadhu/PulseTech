"""The experiment menu. Each entry is a bounded, declared operation; nothing here actuates anything.

A segment is a list of bins (dt, speed factor, slope, thermal substeps). Costs are in points:
1 point per minute, 1 per 5 kJ of electrical energy (added at planning time) and the listed operator
or disruption points. They are placeholders that the plant owner must set.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RUN, COAST, STALL, REST = range(4)
NONE, TACH, THERMOMETER, CLAMP, AIR = range(5)


@dataclass(frozen=True)
class Experiment:
    name: str
    kind: int
    coupled: bool
    bins: np.ndarray = field(repr=False)  # columns: dt [s], speed relative to duty, slope [duty speeds / s]
    handling: float = 0.0  # operator work and disruption, points
    tool: int = NONE
    added_load: float = 0.0  # known torque, N m
    current: float = 0.0  # for STALL, A
    needs: str = ""  # "uncouple", "lock", "tool" or "": what must be available

    @property
    def seconds(self):
        return float(self.bins[:, 0].sum())


def hold(level, seconds, n):
    return [(seconds / n, level, 0.0)] * n


def dither(a, cycles, ramp=1.0):
    """Triangular speed change of +-a around duty: constant acceleration, so inertia torque is visible."""
    out = []
    for _ in range(cycles):
        for start, sign in ((1 - a, 1), (1, 1), (1 + a, -1), (1, -1)):
            out += [(ramp, start + sign * a / 2, sign * a / ramp)]
    return out


def menu(allow=("uncouple", "lock", "tool")):
    E = Experiment
    arr = lambda *parts: np.array([b for p in parts for b in p], float)
    items = [
        E("watch 1 min", RUN, True, arr(hold(1, 60, 6))),
        E("watch 10 min", RUN, True, arr(hold(1, 600, 20))),
        E("speed -15%, 1 min", RUN, True, arr(hold(.85, 60, 6)), 1),
        E("speed +10%, 1 min", RUN, True, arr(hold(1.1, 60, 6)), 1),
        E("speed +10%, 10 min", RUN, True, arr(hold(1.1, 600, 20)), 2),
        E("speed dither 5%", RUN, True, arr(dither(.05, 5)), .5),
        E("speed dither 15%", RUN, True, arr(dither(.15, 5)), 1.5),
        E("known extra load", RUN, True, arr(hold(1, 60, 6)), 3, added_load=.02),
        E("loaded coast-down", COAST, True, arr(hold(1, .6, 6)), 2),
        E("idle, duty speed", RUN, False, arr(hold(1, 40, 4)), 4, needs="uncouple"),
        E("idle, two speeds", RUN, False, arr(hold(.5, 30, 3), hold(1.1, 30, 3)), 4, needs="uncouple"),
        E("idle coast-down", COAST, False, arr(hold(1, 1.6, 8)), 4, needs="uncouple"),
        E("standstill zero", REST, True, arr(hold(0, 10, 2)), 2),
        E("rest 10 min", REST, True, arr(hold(0, 600, 20)), 4),
        E("locked rotor, 1.5 A", STALL, False, arr(hold(0, 10, 2)), 6, current=1.5, needs="lock"),
        E("rest 40 min, then locked rotor", STALL, False, arr(hold(0, 2400, 20), hold(0, 10, 2)), 8, current=1.5, needs="lock"),
        E("reference tachometer", RUN, True, arr(hold(1, 30, 3)), 5, TACH, needs="tool"),
        E("reference thermometer", RUN, True, arr(hold(1, 30, 3)), 4, THERMOMETER, needs="tool"),
        E("reference current clamp", RUN, True, arr(hold(1, 30, 3)), 4, CLAMP, needs="tool"),
        E("air temperature at motor", RUN, True, arr(hold(1, 30, 3)), 2, AIR, needs="tool"),
    ]
    return [e for e in items if not e.needs or e.needs in allow]


PASSIVE = Experiment("passive record", RUN, True, np.array(hold(1, 450, 15) + hold(.92, 450, 15), float))
