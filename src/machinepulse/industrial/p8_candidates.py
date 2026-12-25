"""Competing P8 monitors around the immutable P7 physical predictor."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from neurocore import ReliabilityDecision, ReliableDeviationMonitor

from .p7_benchmark import BenchmarkModel, Episode, ModelStep, P7Model


class P8Model(BenchmarkModel):
    """Keep physical prediction distinct from auxiliary deviation monitoring.

    P7 receives learning only when the caller declares a normal-learning region
    and the monitor authorizes the current sample.  The auxiliary blend is used
    for detection and its own intervals; ``ModelStep.predicted`` remains the P7
    physical prediction, so rollout metrics cannot be confused with the auxiliary
    detector's one-step error.
    """

    def __init__(self, name: str, **monitor_options: Any) -> None:
        self.name = name
        self.physical = P7Model()
        self.monitor = ReliableDeviationMonitor(2, **monitor_options)
        self.last_decision: ReliabilityDecision | None = None
        self.calibration_record_count = 0

    def fit_shared(self, episodes: list[Episode]) -> None:
        self.physical.fit_shared(episodes)

    def fit_adapters(self, episodes: list[Episode]) -> None:
        self.physical.fit_adapters(episodes)

    def calibrate(self, episodes: list[Episode]) -> None:
        records = []
        for episode in episodes:
            if np.any(episode.deviation):
                raise ValueError("deviation records cannot calibrate normal statistics")
            previous = None
            for index, observed in enumerate(episode.observations):
                step = self.physical.observe(episode, index, learn=False)
                health = episode.health[index]
                persistence = observed.copy() if previous is None else previous.copy()
                if not step.warmup and np.any(health > 0):
                    records.append({
                        "entity_id": episode.entity_id,
                        "context_id": episode.context_id,
                        "session_id": episode.session_id,
                        "observed": observed.copy(),
                        "physical_predicted": step.predicted.copy(),
                        "persistence_predicted": persistence,
                        "health": health.copy(),
                        "index": index,
                    })
                previous = health * observed + (1 - health) * persistence
        self.monitor.fit(records)
        self.calibration_record_count = len(records)

    def observe(
        self,
        episode: Episode,
        index: int,
        *,
        learn: bool = False,
        transfer: bool = True,
    ) -> ModelStep:
        # The benchmark label is used only as a defensive learning barrier,
        # never as a monitor input. Production callers must make the same
        # normal-learning declaration through ``learn``.
        normal_learning = bool(learn and not episode.deviation[index])
        # Probe first so the monitor can authorize before any weight/statistic
        # update. Replay from the snapshot only for authorized normal learning.
        before = copy.deepcopy(self.physical) if normal_learning else None
        physical_step = self.physical.observe(episode, index, learn=False, transfer=transfer)
        decision = self.monitor.observe(
            entity_id=episode.entity_id,
            context_id=episode.context_id,
            session_id=episode.session_id,
            observed=episode.observations[index],
            physical_predicted=physical_step.predicted,
            sensor_health=episode.health[index],
            learning_requested=normal_learning,
        )
        if decision.learning_authorized:
            assert before is not None
            self.physical = before
            physical_step = self.physical.observe(
                episode, index, learn=normal_learning, transfer=transfer
            )
        self.last_decision = decision
        return ModelStep(
            predicted=physical_step.predicted,
            predicted_std=decision.interval_half_width / 1.96,
            surprise=decision.evidence,
            update_applied=physical_step.update_applied,
            warmup=physical_step.warmup or decision.abstain,
        )

    def resource_report(self) -> dict[str, Any]:
        physical = self.physical.resource_report()
        monitor = self.monitor.resource_report()
        persistent = int(physical["persistent_state_bytes"] + monitor["monitor_persistent_state_bytes"])
        transient = int(physical["transient_state_bytes"] + monitor["monitor_transient_state_bytes"])
        return {
            **physical,
            **monitor,
            "persistent_state_bytes": persistent,
            "transient_state_bytes": transient,
            "combined_array_payload_bytes": persistent + transient,
            "prediction_multiply_adds": int(
                physical["prediction_multiply_adds"] + monitor["monitor_prediction_multiply_adds"]
            ),
        }

    def checkpoint(self) -> dict[str, Any]:
        return {
            "schema": "machinepulse.p8-model",
            "version": 1,
            "physical": self.physical.circuit.checkpoint(),
            "monitor": self.monitor.checkpoint(),
        }


def build_p8_models() -> dict[str, P8Model]:
    """Frozen development candidates; no test-seed-dependent model selection."""

    return {
        "p8_global_rms": P8Model("p8_global_rms"),
        "p8_global_robust": P8Model("p8_global_robust", scale_mode="robust"),
        "p8_entity_robust": P8Model(
            "p8_entity_robust", scale_mode="robust", entity_conditioned=True
        ),
        "p8_unsigned_sequential": P8Model(
            "p8_unsigned_sequential",
            scale_mode="robust",
            entity_conditioned=True,
            evidence_mode="unsigned_timescales",
        ),
        "p8_signed_cusum": P8Model(
            "p8_signed_cusum",
            scale_mode="robust",
            entity_conditioned=True,
            evidence_mode="signed_cusum",
        ),
        "p8_aux_conservative": P8Model("p8_aux_conservative", physical_weight=0.25),
        "p8_aux_sensitive": P8Model(
            "p8_aux_sensitive",
            physical_weight=0.25,
            scale_mode="robust",
            entity_conditioned=True,
            evidence_mode="signed_timescales",
        ),
        "p8_aux_conformal": P8Model(
            "p8_aux_conformal",
            physical_weight=0.25,
            conformal=True,
            adaptive_quantile=True,
        ),
        "p8_aux_tradeoff": P8Model(
            "p8_aux_tradeoff",
            physical_weight=0.50,
            scale_mode="robust",
            entity_conditioned=True,
            evidence_mode="unsigned_timescales",
        ),
    }
