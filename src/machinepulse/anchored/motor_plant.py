"""Simulation-only truth plant for the DC-motor study. Never imported by the monitor.

It is deliberately richer than the inference model in ``motor_monitor``: Stribeck and
temperature-dependent friction, speed- and temperature-dependent convection, a current
form factor, partial friction heating, sensor gain errors, thermistor lag, correlated
low-frequency sensor noise, and machine-to-machine parameter spread. Parameter values
are representative of a 24 V, ~60 W brushed motor; they are not a datasheet or a
measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STEP = 0.004
WINDOW = 1.0
TEST_PERIOD, TEST_IDLE, TEST_ZERO = 240, 8, 4
CHANNELS = ("V", "i", "i2", "w", "Th", "Ta", "torque")

# Scenario -> list of (fault, size, shape). Sizes are physical truth, hidden from inference.
SCENARIOS = {
    "healthy_nominal": [],
    "healthy_novel_load": [],
    "healthy_transitions": [],
    "healthy_supply_disturbance": [],
    "healthy_ambient_change": [],
    "healthy_missing_data": [],
    # Wear inside the stated healthy tolerance. Labelled healthy by specification.
    "healthy_tolerated_wear": [("resistance", 0.03, "ramp"), ("friction", 0.12, "ramp")],
    "healthy_delayed_data": [],
    "resistance_abrupt": [("resistance", 0.25, "step")],
    "resistance_gradual": [("resistance", 0.40, "ramp")],
    "friction_abrupt": [("friction", 0.80, "step")],
    "friction_gradual": [("friction", 1.20, "ramp")],
    "cooling_abrupt": [("cooling", 0.60, "step")],
    "magnet_abrupt": [("magnet", -0.10, "step")],
    "current_bias": [("current_sensor", 0.25, "step")],
    "current_drift": [("current_sensor", 0.40, "ramp")],
    "temperature_bias": [("temperature_sensor", 6.0, "step")],
    "temperature_drift": [("temperature_sensor", 10.0, "ramp")],
    "encoder_scale": [("speed_sensor", -0.06, "step")],
    "friction_with_load_rise": [("friction", 0.80, "step")],
    "resistance_missing_data": [("resistance", 0.25, "step")],
    "resistance_and_temperature_sensor": [("resistance", 0.25, "step"), ("temperature_sensor", 6.0, "step")],
    "friction_and_current_sensor": [("friction", 0.80, "step"), ("current_sensor", 0.25, "step")],
}
HEALTHY = tuple(n for n in SCENARIOS if n.startswith("healthy"))


@dataclass
class Records:
    """Window-rate measurements given to every monitor, plus scoring-only labels."""

    data: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    idle: np.ndarray  # declared self-test windows (process decoupled)
    zero: np.ndarray  # declared standstill windows
    machine: np.ndarray
    scenario: list[str]
    onset: np.ndarray
    label: np.ndarray = field(repr=False)


def draw_machines(rng, count):
    def spread(center, relative):
        return center * np.exp(rng.normal(0, relative, count).clip(-2 * relative, 2 * relative))

    return {
        "R": spread(0.90, 0.10), "L": spread(0.9e-3, 0.1), "Ke": spread(0.052, 0.08),
        "J": spread(2.0e-4, 0.2), "Tc": spread(0.008, 0.2), "B": spread(2.5e-5, 0.2),
        "Cw": spread(40.0, 0.15), "Ch": spread(180.0, 0.15), "Rwh": spread(1.2, 0.15),
        "Rha": spread(3.0, 0.12), "beta": spread(0.0015, 0.2), "alpha": spread(0.0039, 0.02),
        "eta": rng.uniform(0.75, 0.95, count), "form": rng.uniform(1.0, 1.05, count),
        "gV": rng.normal(1, 0.004, count), "gi": rng.normal(1, 0.008, count),
        "oi": rng.normal(0, 0.012, count), "oT": rng.normal(0, 0.4, count),
        "oA": rng.normal(0, 0.25, count), "gt": rng.normal(1, 0.01, count),
        "ot": rng.normal(0, 0.001, count),
    }


def schedule(rng, scenario, seconds, commissioning=False):
    """Window-rate voltage command, load torque, and declared self-test masks."""
    volts, load = np.empty(seconds), np.empty(seconds)
    low, high = (0.02, 0.10)
    if scenario == "healthy_novel_load":
        low, high = (0.10, 0.17)
    hold = (20, 60) if scenario == "healthy_transitions" else (40, 180)
    for target, bounds in ((volts, (12.0, 24.0)), (load, (low, high))):
        t = 0
        while t < seconds:
            n = int(rng.integers(*hold))
            target[t:t + n] = rng.uniform(*bounds)
            t += n
    wander = np.zeros(seconds)
    for t in range(1, seconds):
        wander[t] = 0.98 * wander[t - 1] + 0.2 * rng.normal()
    load = np.maximum(load * (1 + 0.08 * wander), 0.0)
    if scenario == "healthy_supply_disturbance":
        t = np.arange(seconds)
        volts = volts * (1 - 0.12 * (np.sin(t / 7.0) > 0.6)) + 0.4 * np.sin(t / 3.1)
    phase = np.arange(seconds) % TEST_PERIOD
    offset = 20 if commissioning else 120
    idle = (phase >= offset) & (phase < offset + TEST_IDLE)
    zero = (phase >= offset + TEST_IDLE) & (phase < offset + TEST_IDLE + TEST_ZERO)
    load[idle | zero] = 0.0
    if commissioning:  # unloaded speeds spread over the range identify Tc and B
        volts[idle] = np.resize([12.0, 24.0, 18.0], seconds)[(np.arange(seconds) // TEST_PERIOD)][idle]
    else:
        volts[idle] = 18.0
    volts[zero] = 0.0
    return volts, load, idle, zero


def simulate(machines, rows, seconds, seed, *, commissioning=False, faults=None):
    """Run ``rows`` = [(machine index, scenario name)] in one batch.

    ``faults`` overrides SCENARIOS (used by the fault-size sweep).
    """
    count = len(rows)
    index = np.array([m for m, _ in rows])
    p = {k: v[index] for k, v in machines.items()}
    book = faults or SCENARIOS
    children = np.random.SeedSequence(seed).spawn(count + 1)
    rng = np.random.default_rng(children[-1])
    volts, load = np.empty((count, seconds)), np.empty((count, seconds))
    idle, zero = np.zeros((count, seconds), bool), np.zeros((count, seconds), bool)
    ambient = np.empty((count, seconds))
    size = {k: np.zeros((count, seconds)) for k in (
        "resistance", "friction", "cooling", "magnet", "current_sensor", "speed_sensor", "temperature_sensor")}
    label = np.zeros((count, seconds), bool)
    onset = np.full(count, seconds)
    t = np.arange(seconds)
    for r, (_, name) in enumerate(rows):
        local = np.random.default_rng(children[r])
        volts[r], load[r], idle[r], zero[r] = schedule(local, name, seconds, commissioning)
        drift = 8.0 if name == "healthy_ambient_change" else 1.0
        ambient[r] = local.uniform(18, 30) + drift * np.sin(2 * np.pi * t / 1500 + local.uniform(0, 6))
        start = int(local.uniform(0.35, 0.5) * seconds)
        for fault, magnitude, shape in book.get(name, []):
            profile = (t >= start) * (1.0 if shape == "step" else np.clip((t - start) / 400, 0, 1))
            size[fault][r] = magnitude * profile
            if name not in HEALTHY:
                onset[r] = start
                label[r] = t >= start
        if name == "friction_with_load_rise":
            load[r, start:] = np.where(load[r, start:] > 0, load[r, start:] + 0.03, 0)
    current, speed = np.zeros(count), np.zeros(count)
    winding = ambient[:, 0].copy()
    housing = winding.copy()
    if not commissioning:  # operating episodes start from an arbitrary warm state
        housing += rng.uniform(0, 25, count)
        winding = housing + rng.uniform(0, 6, count)
    probe = housing.copy()
    out = {c: np.empty((count, seconds)) for c in CHANNELS}
    steps = round(WINDOW / STEP)
    phase = rng.uniform(0, 6, count)
    for k in range(seconds):
        resistance = p["R"] * (1 + size["resistance"][:, k])
        ke0 = p["Ke"] * (1 + size["magnet"][:, k])
        rha = p["Rha"] * (1 + size["cooling"][:, k])
        drag = 1 + size["friction"][:, k]
        sums = np.zeros((5, count))
        ke = ke0 * (1 - p["beta"] * (housing - 25))
        r_hot = resistance * (1 + p["alpha"] * (winding - 25))
        decay = np.exp(-STEP * r_hot / p["L"])
        viscous = p["B"] * np.clip(1 - 0.005 * (housing - 45), 0.6, 1.4)
        for j in range(steps):
            # Exact current update for speed frozen over the step, then the mechanics.
            goal = (volts[:, k] - ke * speed) / r_hot
            current = goal + (current - goal) * decay
            brake = drag * (p["Tc"] * (1 + 0.5 * np.exp(-speed / 20)) + viscous * speed)
            pulse = load[:, k] * (1 + 0.2 * np.sin(phase + 5.0 * (k + j * STEP)))
            moving = ke * current - pulse - brake
            speed = np.maximum(speed + STEP / p["J"] * moving, 0.0)
            brake = np.where(speed > 0, brake, 0.0)
            sums += (current, current * current, speed, brake * speed, pulse)
        mean_i, mean_i2, mean_w, friction_power, mean_load = sums / steps
        copper = p["form"] * mean_i2 * r_hot
        rise = np.maximum(housing - ambient[:, k], 0.0)
        convection = (housing - ambient[:, k]) / rha
        convection *= (1 + 0.15 * (mean_w / 400 - 0.5)) * np.maximum(rise / 30, 0.05) ** 0.1
        flow = (winding - housing) / p["Rwh"]
        winding = winding + WINDOW * (copper - flow) / p["Cw"]
        housing = housing + WINDOW * (flow + p["eta"] * friction_power - convection) / p["Ch"]
        probe += (housing - probe) * (1 - np.exp(-WINDOW / 3.0))
        out["V"][:, k], out["i"][:, k], out["i2"][:, k] = volts[:, k], mean_i, mean_i2
        out["w"][:, k], out["Th"][:, k], out["Ta"][:, k] = mean_w, probe, ambient[:, k]
        out["torque"][:, k] = mean_load
    # Sensors. White ADC noise is negligible after 1 s averaging; correlated error is not.
    def coloured(sd):
        noise = rng.normal(0, sd, (count, seconds))
        for k in range(1, seconds):
            noise[:, k] = 0.9 * noise[:, k - 1] + np.sqrt(1 - 0.81) * noise[:, k]
        return noise + rng.normal(0, sd, (count, seconds))

    g = {k: v[:, None] for k, v in p.items()}
    data = {
        "V": g["gV"] * out["V"] + coloured(0.006),
        "i": g["gi"] * out["i"] + g["oi"] + size["current_sensor"] + coloured(0.004),
        "w": out["w"] * (1 + size["speed_sensor"]) + rng.normal(0, 0.03, (count, seconds)),
        "Th": out["Th"] + g["oT"] + size["temperature_sensor"] + coloured(0.12),
        "Ta": out["Ta"] + g["oA"] + coloured(0.1),
        "torque": g["gt"] * out["torque"] + g["ot"] + coloured(0.0008),
    }
    # The meter squares the *measured* current, so a current-sensor fault contaminates it.
    data["i2"] = g["gi"] ** 2 * (out["i2"] - out["i"] ** 2) + data["i"] ** 2
    lag = np.array([10 if name == "healthy_delayed_data" else 2 for _, name in rows])
    column = np.maximum(t[None, :] - lag[:, None], 0)
    data["Th"] = np.take_along_axis(data["Th"], column, axis=1)
    data["Th"] = np.round(data["Th"] / 0.0625) * 0.0625
    delayed = np.array([name == "healthy_delayed_data" for _, name in rows])
    skewed = 0.8 * data["i"][:, 1:] + 0.2 * data["i"][:, :-1]  # 200 ms current/voltage skew
    data["i"][delayed, 1:] = skewed[delayed]
    loss = np.array([0.25 if name.endswith("missing_data") else 0.03 for _, name in rows])
    valid = {c: rng.random((count, seconds)) >= loss[:, None] for c in ("E", "Th", "torque")}
    return Records(data, valid, idle, zero, index, [n for _, n in rows], onset, label)
