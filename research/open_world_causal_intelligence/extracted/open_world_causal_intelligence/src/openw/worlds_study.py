"""Commissioning in either world. World A repeats the previous study exactly."""
import numpy as np

from seek import study
from seek.infer import commission
from seek.menu import menu
from seek.plant import draw_machine

from .world_b import MachineB
from .worlds import Machine


def commissioned(seed, cfg, world="a"):
    if world == "a":
        return (*study.commissioned(seed, cfg), Machine)
    rng = np.random.default_rng([seed, 1])
    q = draw_machine(rng)
    by = {e.name: e for e in menu()}
    anchor, chi, _, _ = commission(MachineB(q, rng, warm=False), [by[n] for n in study.COMMISSION], cfg, q["duty"])
    return q, anchor, chi, MachineB
