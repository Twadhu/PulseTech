"""Long-sequence truth simulator. Never imported by any learner.

Physics are those of ``frozen/motor_plant.py`` plus two healthy environmental effects the
monitors are not told about: lubricant friction that depends on temperature with a
machine-specific coefficient, and forced or blocked airflow that changes cooling. The
airflow command and ambient temperature are measured and given to every method.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .frozen import motor_plant as old

COORDS = ("resistance", "magnet", "friction", "cooling", "current_sensor", "speed_sensor", "temperature_sensor")
ADDITIVE = (False, False, False, False, True, False, True)
# name: ambient, airflow, load range, voltage range
CONTEXTS = {
    "base": (24.0, 0.0, (0.02, 0.10), (12.0, 24.0)),
    "cold": (-5.0, 0.0, (0.02, 0.10), (12.0, 24.0)),
    "hot": (42.0, 0.0, (0.02, 0.10), (12.0, 24.0)),
    "fan": (24.0, 1.0, (0.02, 0.10), (12.0, 24.0)),
    "enclosed": (24.0, -0.8, (0.02, 0.10), (12.0, 24.0)),
    "heavy": (24.0, 0.0, (0.10, 0.17), (16.0, 24.0)),
    "coldfan": (0.0, 0.8, (0.02, 0.10), (12.0, 24.0)),
}


@dataclass
class Records:
    data: dict
    valid: dict
    idle: np.ndarray
    zero: np.ndarray
    machine: np.ndarray
    airflow: np.ndarray
    context: list = field(default_factory=list)  # session labels, for scoring only
    fault: np.ndarray | None = None  # truth in monitor coordinates, scoring only
    drag: np.ndarray | None = None  # true mean friction torque, scoring only
    rha: np.ndarray | None = None  # true effective housing-to-ambient resistance, scoring only


def draw_machines(rng, count, old_physics=False, mismatch=False):
    m = old.draw_machines(rng, count)
    m["kT"] = np.zeros(count) if old_physics else rng.uniform(0.006, 0.018, count)
    m["kA"] = np.zeros(count) if old_physics else rng.uniform(0.3, 0.6, count)
    m["kL"], m["kQ"] = np.zeros(count), np.zeros(count)
    if mismatch:  # healthy effects that no learner has a feature for
        m["kT"] *= 1.5
        m["kL"], m["kQ"] = rng.uniform(1.0, 2.5, count), rng.uniform(0.05, 0.15, count)
    return m


@njit(cache=True)
def _run(volts, load, ambient, airflow, size, p, housing, winding, phase, step, sub, out):
    R, L, Ke, J, Tc, B, Cw, Ch, Rwh, Rha, beta, alpha, eta, form, kT, kA, kL, kQ = p
    current = speed = 0.0
    probe = housing
    lag = 1 - np.exp(-1.0 / 3.0)
    for k in range(len(volts)):
        r_hot = R * (1 + size[0, k]) * (1 + alpha * (winding - 25))
        ke = Ke * (1 + size[1, k]) * (1 - beta * (housing - 25))
        drag = (1 + size[2, k]) * np.exp(-kT * (housing - 45) + kL * (load[k] - 0.06))
        decay = np.exp(-step * r_hot / L)
        viscous = B * min(max(1 - 0.005 * (housing - 45), 0.6), 1.4)
        si = si2 = sw = sf = sl = sb = 0.0
        for j in range(sub):
            goal = (volts[k] - ke * speed) / r_hot
            current = goal + (current - goal) * decay
            brake = drag * (Tc * (1 + 0.5 * np.exp(-speed / 20)) + viscous * speed)
            pulse = load[k] * (1 + 0.2 * np.sin(phase + 5.0 * (k + j * step)))
            speed = max(speed + step / J * (ke * current - pulse - brake), 0.0)
            if speed <= 0:
                brake = 0.0
            si += current
            si2 += current * current
            sw += speed
            sf += brake * speed
            sl += pulse
            sb += brake
        copper = form * si2 / sub * r_hot
        rise = max(housing - ambient[k], 0.0)
        rha = Rha * (1 + size[3, k]) * np.exp(-kA * airflow[k] + kQ * airflow[k] ** 2)
        rha /= (1 + 0.15 * (sw / sub / 400 - 0.5)) * max(rise / 30, 0.05) ** 0.1
        flow = (winding - housing) / Rwh
        winding += (copper - flow) / Cw
        housing += (flow + eta * sf / sub - (housing - ambient[k]) / rha) / Ch
        probe += (housing - probe) * lag
        out[0, k], out[1, k], out[2, k], out[3, k] = si / sub, si2 / sub, sw / sub, probe
        out[4, k], out[5, k], out[6, k] = sl / sub, sb / sub, rha


@njit(cache=True)
def _ar1(noise, a):
    for k in range(1, len(noise)):
        noise[k] = a * noise[k - 1] + np.sqrt(1 - a * a) * noise[k]
    return noise


def simulate(machines, plans, *, commissioning=False):
    """plans: dicts with machine, seed, sessions [(context, seconds)], fault (7, T) sizes,
    optional loss (T,) extra missing probability, delayed flag, ambient_wave amplitude."""
    count = len(plans)
    seconds = len(plans[0]["fault"][0])
    data = {c: np.empty((count, seconds)) for c in ("V", "i", "i2", "w", "Th", "Ta", "torque")}
    valid = {c: np.empty((count, seconds), bool) for c in ("E", "Th", "torque")}
    idle, zero = np.zeros((count, seconds), bool), np.zeros((count, seconds), bool)
    air, drag, rha = (np.empty((count, seconds)) for _ in range(3))
    truth = np.zeros((count, 7, seconds), np.float32)
    keys = ("R", "L", "Ke", "J", "Tc", "B", "Cw", "Ch", "Rwh", "Rha", "beta", "alpha", "eta", "form", "kT", "kA",
            "kL", "kQ")
    t = np.arange(seconds)
    for r, plan in enumerate(plans):
        m, rng = plan["machine"], np.random.default_rng(plan["seed"])
        p = {k: v[m] for k, v in machines.items()}
        volts, load, ambient, airflow = (np.empty(seconds) for _ in range(4))
        at = 0
        for name, length in plan["sessions"]:
            amb, a, loads, vs = plan.get("contexts", CONTEXTS)[name]
            part = slice(at, at + length)
            v, q, idle[r, part], zero[r, part] = old.schedule(rng, name, length, commissioning)
            running = ~(idle[r, part] | zero[r, part])
            # Rescale the frozen schedule's ranges to this context's ranges.
            volts[part] = np.where(running, vs[0] + (v - 12) / 12 * (vs[1] - vs[0]), v)
            load[part] = np.where(running, np.maximum(loads[0] + (q - 0.02) / 0.08 * (loads[1] - loads[0]), 0), 0)
            ambient[part] = amb + rng.uniform(-3, 3)
            airflow[part] = a
            at += length
        assert at == seconds
        ambient += plan.get("ambient_wave", 1.0) * np.sin(2 * np.pi * t / 1500 + rng.uniform(0, 6))
        size = np.asarray(plan["fault"], float)
        if commissioning:
            warm, extra = 0.0, 0.0
        else:
            warm, extra = rng.uniform(0, 25), rng.uniform(0, 6)
        out = np.empty((7, seconds))
        start = ambient[0] + warm
        _run(volts, load, ambient, airflow, size, tuple(float(p[k]) for k in keys), start, start + extra,
             rng.uniform(0, 6), old.STEP, round(1 / old.STEP), out)

        def coloured(sd, rng=rng):
            return _ar1(rng.normal(0, sd, seconds), 0.9) + rng.normal(0, sd, seconds)

        i, i2, w, probe, pulse, drag[r], rha[r] = out
        data["V"][r] = p["gV"] * volts + coloured(0.006)
        data["i"][r] = p["gi"] * i + p["oi"] + size[4] + coloured(0.004)
        data["w"][r] = w * (1 + size[5]) + rng.normal(0, 0.03, seconds)
        temp = probe + p["oT"] + size[6] + coloured(0.12)
        data["Ta"][r] = ambient + p["oA"] + coloured(0.1)
        data["torque"][r] = p["gt"] * pulse + p["ot"] + coloured(0.0008)
        data["i2"][r] = p["gi"] ** 2 * (i2 - i**2) + data["i"][r] ** 2
        lag = 10 if plan.get("delayed") else 2
        data["Th"][r] = np.round(temp[np.maximum(t - lag, 0)] / 0.0625) * 0.0625
        if plan.get("delayed"):
            data["i"][r, 1:] = 0.8 * data["i"][r, 1:] + 0.2 * data["i"][r, :-1]
        loss = 0.03 + np.asarray(plan.get("loss", 0.0))
        for c in valid:
            valid[c][r] = rng.random(seconds) >= loss
        air[r] = airflow
        for j in range(7):
            truth[r, j] = size[j] if ADDITIVE[j] else np.log1p(size[j])
    return Records(data, valid, idle, zero, np.array([p["machine"] for p in plans]), air,
                   [p["sessions"] for p in plans], truth, drag, rha)


def commission_run(machines, seed, count, seconds=2400):
    plans = [{"machine": m, "seed": [seed, 2, m], "sessions": [("base", seconds)], "fault": np.zeros((7, seconds))}
             for m in range(count)]
    return simulate(machines, plans, commissioning=True)
