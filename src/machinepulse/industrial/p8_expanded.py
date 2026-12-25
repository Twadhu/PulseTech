"""Deterministic P8 stress episodes; original P7 generation remains untouched."""

from __future__ import annotations

import numpy as np

from .p7_benchmark import Episode


def make_expanded_episodes(seed: int, length: int = 256) -> dict[str, list[Episode]]:
    """Generate evaluation-only sensor, dynamics, transition, and SNR stresses.

    No expanded episode is used for shared fitting, adapters, or thresholds.
    Deviation labels describe injected evaluation events, not inferred health.
    """

    def generate(
        scenario: str,
        entity_id: str,
        *,
        steps: int,
        transition: bool = False,
        gradual: bool = False,
        sensor_bias: bool = False,
        sensor_drift: bool = False,
        combined: bool = False,
        noise_scale: float = 1.0,
        variable_delay: bool = False,
    ) -> Episode:
        rng = np.random.default_rng(seed + 9109 + sum(map(ord, scenario)))
        parameters = {
            "entity-a": (1.0, 1.2, 0.18, 0.9, 1),
            "entity-b": (1.5, 0.8, 0.24, 1.2, 2),
            "entity-c": (0.8, 1.6, 0.14, -0.75, 1),
        }[entity_id]
        observations = np.zeros((steps, 2))
        actions = np.zeros((steps, 2))
        health = np.ones((steps, 2))
        deviation = np.zeros(steps, dtype=bool)
        history = np.zeros((3, 2))
        state = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.1, 0.1)])
        drive = 0.0
        for index in range(steps):
            fraction = index / steps
            load = 2.25 if not transition or fraction >= 0.55 else 0.8
            drive = 0.82 * drive + 0.18 * rng.uniform(-1, 1)
            drive += 0.12 * np.sin(index * 0.071 + load)
            brake = 0.5 + 0.45 * np.sin(index * 0.037 + load * 2)
            actions[index] = [drive, brake]
            history[1:] = history[:-1]
            history[0] = actions[index]
            delay = (1 + (index // 17) % 2) if variable_delay else parameters[4]
            delayed = history[min(delay, 2)]
            active = (gradual or combined) and fraction >= 0.45
            deviation[index] = (
                active
                or (sensor_bias and fraction >= 0.55)
                or (sensor_drift and fraction >= 0.40)
            )
            if gradual or combined:
                spring_scale = 1.0 + 1.4 * min(1.0, max(0.0, (fraction - 0.45) / 0.35))
            else:
                spring_scale = 1.0
            mass0, spring0, damping0, gain0, _ = parameters
            mass = mass0 + 0.32 * load
            spring = spring0 * (1 + 0.16 * load) * spring_scale
            damping = damping0 * (1 + 0.1 * load)
            gain = gain0 / (1 + 0.22 * load)
            position, velocity = state
            acceleration = (
                -spring * position - 0.22 * position**3 - damping * velocity
                - 0.18 * max(0.0, delayed[1]) * velocity + gain * delayed[0]
            ) / mass
            velocity = np.clip(velocity + 0.055 * acceleration, -4, 4)
            position = np.clip(position + 0.055 * velocity, -3, 3)
            state = np.array([position, velocity])
            observations[index] = state + rng.normal([0, 0], noise_scale * np.array([0.008, 0.015]))
            if sensor_bias and fraction >= 0.55:
                observations[index, 0] += 0.12
            if sensor_drift and fraction >= 0.40:
                observations[index, 1] += 0.30 * (fraction - 0.40)
            dropout = rng.random(2) < 0.025
            if index % 79 in (30, 31, 32, 33, 34):
                dropout[index % 2] = True
            if index % 113 in (60, 61, 62):
                dropout[:] = True
            if combined and index % 97 in (40, 41, 42, 43, 44, 45, 46):
                dropout[0] = True
            health[index, dropout] = 0.0
            observations[index, dropout] = 0.0
        return Episode(
            entity_id=entity_id,
            context_id="condition-3",
            session_id=f"p8-{scenario}-{entity_id}-s{seed}",
            observations=observations,
            actions=actions,
            health=health,
            deviation=deviation,
            split=scenario,
        )

    scenarios = {
        "extended_normal": [generate("extended_normal", entity, steps=2 * length) for entity in ("entity-a", "entity-b", "entity-c")],
        "legitimate_transition": [generate("legitimate_transition", entity, steps=length, transition=True) for entity in ("entity-a", "entity-b")],
        "sensor_bias": [generate("sensor_bias", entity, steps=length, sensor_bias=True) for entity in ("entity-a", "entity-b")],
        "sensor_drift": [generate("sensor_drift", entity, steps=length, sensor_drift=True) for entity in ("entity-a", "entity-b")],
        "gradual_deviation": [generate("gradual_deviation", entity, steps=length, gradual=True) for entity in ("entity-a", "entity-b", "entity-c")],
        "combined_disturbance": [generate("combined_disturbance", entity, steps=length, combined=True, sensor_bias=True) for entity in ("entity-a", "entity-b")],
        "low_noise": [generate("low_noise", entity, steps=length, noise_scale=0.375) for entity in ("entity-a", "entity-b")],
        "high_noise": [generate("high_noise", entity, steps=length, noise_scale=3.0) for entity in ("entity-a", "entity-b")],
        "variable_action_delay": [generate("variable_action_delay", "entity-b", steps=length, variable_delay=True)],
    }
    return scenarios
