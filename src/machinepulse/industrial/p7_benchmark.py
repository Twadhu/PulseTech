"""Reproducible P7 synthetic benchmark and compact model controls.

All models consume the same chronological observations, actions, and health
masks except the historical P6 control, whose public behavior is preserved.
No fault labels are used to train normal physical predictors.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from neurocore import ActionPhysicalPredictionCircuit, EventPredictiveMemory


@dataclass
class Episode:
    entity_id: str
    context_id: str
    session_id: str
    observations: np.ndarray
    actions: np.ndarray
    health: np.ndarray
    deviation: np.ndarray
    split: str
    adaptation_steps: int = 0


@dataclass
class ModelStep:
    predicted: np.ndarray
    predicted_std: np.ndarray
    surprise: float
    update_applied: bool
    warmup: bool


@dataclass
class EvaluationAccumulator:
    squared_error: float = 0.0
    error_count: int = 0
    squared_error_by_channel: np.ndarray | None = None
    count_by_channel: np.ndarray | None = None
    normal_alarms: int = 0
    normal_count: int = 0
    detected_deviations: int = 0
    deviation_count: int = 0
    updates: int = 0
    eligible: int = 0
    observations: int = 0
    latency_nanoseconds: int = 0
    residuals: list[np.ndarray] = field(default_factory=list)
    surprises: list[float] = field(default_factory=list)
    deviations: list[bool] = field(default_factory=list)
    health: list[np.ndarray] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)


def make_synthetic_episodes(seed: int, length: int = 256) -> dict[str, list[Episode]]:
    """Generate nonlinear, delayed, drifting multi-entity physical dynamics."""

    rng = np.random.default_rng(seed)
    entities = {
        "entity-a": {"mass": 1.0, "spring": 1.2, "damping": 0.18, "gain": 0.9, "delay": 1},
        "entity-b": {"mass": 1.5, "spring": 0.8, "damping": 0.24, "gain": 1.2, "delay": 2},
        "entity-c": {"mass": 0.8, "spring": 1.6, "damping": 0.14, "gain": -0.75, "delay": 1},
    }
    loads = {"condition-0": 0.15, "condition-1": 0.8, "condition-2": 1.55, "condition-3": 2.25}

    def generate(
        entity_id: str,
        context_id: str,
        session_id: str,
        split: str,
        steps: int,
        adaptation_steps: int = 0,
        process_deviation: bool = False,
    ) -> Episode:
        parameters = entities[entity_id]
        load = loads[context_id]
        observations = np.zeros((steps, 2))
        actions = np.zeros((steps, 2))
        health = np.ones((steps, 2))
        deviation = np.zeros(steps, dtype=bool)
        action_history = np.zeros((3, 2))
        state = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.1, 0.1)])
        drive = 0.0
        for index in range(steps):
            drive = 0.82 * drive + 0.18 * rng.uniform(-1.0, 1.0)
            drive += 0.12 * np.sin(index * 0.071 + load)
            brake = 0.5 + 0.45 * np.sin(index * 0.037 + load * 2.0)
            actions[index] = [drive, brake]
            action_history[1:] = action_history[:-1]
            action_history[0] = actions[index]
            delayed = action_history[min(parameters["delay"], 2)]
            drift = 1.0 + (0.35 * max(0.0, index - steps * 0.35) / steps if split == "unseen" else 0.0)
            is_deviation = process_deviation and index >= int(steps * 0.55)
            deviation[index] = is_deviation
            spring_scale = 2.4 if is_deviation else 1.0
            mass = parameters["mass"] + 0.32 * load
            spring = parameters["spring"] * (1.0 + 0.16 * load) * spring_scale
            damping = parameters["damping"] * drift * (1.0 + 0.1 * load)
            gain = parameters["gain"] / (1.0 + 0.22 * load)
            position, velocity = state
            acceleration = (
                -spring * position
                -0.22 * position**3
                -damping * velocity
                -0.18 * max(0.0, delayed[1]) * velocity
                + gain * delayed[0]
            ) / mass
            velocity = np.clip(velocity + 0.055 * acceleration, -4.0, 4.0)
            position = np.clip(position + 0.055 * velocity, -3.0, 3.0)
            state = np.array([position, velocity])
            observations[index] = state + rng.normal([0.0, 0.0], [0.008, 0.015])
            dropout = rng.random(2) < 0.025
            if index % 79 in (30, 31, 32, 33, 34):
                dropout[index % 2] = True
            if index % 113 in (60, 61, 62):
                dropout[:] = True
            health[index, dropout] = 0.0
            observations[index, dropout] = 0.0
        return Episode(
            entity_id=entity_id,
            context_id=context_id,
            session_id=f"{session_id}-s{seed}",
            observations=observations,
            actions=actions,
            health=health,
            deviation=deviation,
            split=split,
            adaptation_steps=adaptation_steps,
        )

    splits: dict[str, list[Episode]] = {
        "train": [], "calibration": [], "unseen": [], "novel": [], "retention": [], "deviation": []
    }
    for entity_id in ("entity-a", "entity-b"):
        for context_id in ("condition-0", "condition-1"):
            splits["train"].append(generate(entity_id, context_id, f"train-{entity_id}-{context_id}", "train", length))
            splits["calibration"].append(generate(entity_id, context_id, f"calibration-{entity_id}-{context_id}", "calibration", length // 2))
    for entity_id in entities:
        splits["unseen"].append(generate(entity_id, "condition-2", f"unseen-{entity_id}", "unseen", length, adaptation_steps=length // 3))
        splits["novel"].append(generate(entity_id, "condition-3", f"novel-{entity_id}", "novel", length // 2))
        splits["deviation"].append(generate(entity_id, "condition-2", f"deviation-{entity_id}", "deviation", length, process_deviation=True))
    for entity_id in ("entity-a", "entity-b"):
        for context_id in ("condition-0", "condition-1"):
            splits["retention"].append(generate(entity_id, context_id, f"retention-{entity_id}-{context_id}", "retention", length // 2))
    return splits


def fit_ridge(features: np.ndarray, targets: np.ndarray, health: np.ndarray, ridge: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = np.maximum(health, 1e-6)
    design = features.T @ (features * weights[:, :1])
    design += ridge * np.eye(features.shape[1])
    readout = np.linalg.solve(design, features.T @ (targets * weights))
    residual = targets - features @ readout
    variance = np.sum(weights * residual**2, axis=0) / np.maximum(weights.sum(axis=0), 1e-12)
    return readout, np.maximum(variance, 1e-4), np.linalg.inv(design)


def collect_features(tracker: EventPredictiveMemory, episodes: list[Episode], prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    health: list[np.ndarray] = []
    for episode in episodes:
        session_id = f"{prefix}-{episode.session_id}"
        tracker.open(episode.entity_id, episode.context_id, session_id)
        for index, observed in enumerate(episode.observations):
            session = tracker.sessions[(episode.entity_id, episode.context_id, session_id)]
            if session.initialized:
                features.append(tracker.features(episode.entity_id, episode.context_id, session_id))
                targets.append(observed)
                health.append(episode.health[index])
            tracker.observe(episode.entity_id, observed, action=episode.actions[index], context_id=episode.context_id, session_id=session_id, sensor_health=episode.health[index])
    return np.asarray(features), np.asarray(targets), np.asarray(health)


class BenchmarkModel:
    name = "base"
    def fit_shared(self, episodes: list[Episode]) -> None:
        del episodes
    def fit_adapters(self, episodes: list[Episode]) -> None:
        del episodes
    def observe(self, episode: Episode, index: int, *, learn: bool = False, transfer: bool = True) -> ModelStep:
        raise NotImplementedError
    def resource_report(self) -> dict[str, Any]:
        return {"persistent_state_bytes": 0, "transient_state_bytes": 0}


class PersistenceModel(BenchmarkModel):
    name = "persistence"
    def __init__(self) -> None:
        self.previous: dict[tuple[str, str, str], np.ndarray] = {}
        self.variance = np.ones(2)
    def observe(self, episode: Episode, index: int, *, learn: bool = False, transfer: bool = True) -> ModelStep:
        del learn, transfer
        key = (episode.entity_id, episode.context_id, episode.session_id)
        observed = episode.observations[index]
        health = episode.health[index]
        if key not in self.previous:
            predicted = observed.copy()
            warmup = True
        else:
            predicted = self.previous[key].copy()
            warmup = False
        residual = (observed - predicted) * health
        surprise = float(np.sqrt(np.mean(residual[health > 0] ** 2))) if np.any(health > 0) else 0.0
        self.previous[key] = health * observed + (1.0 - health) * predicted
        return ModelStep(predicted, self.variance.copy(), surprise, False, warmup)
    def resource_report(self) -> dict[str, Any]:
        return {"persistent_state_bytes": 0, "transient_state_bytes": int(sum(v.nbytes for v in self.previous.values()))}


class P6Model(BenchmarkModel):
    """Unmodified P6 circuit; session identifiers intentionally have no effect."""
    name = "p6"
    def __init__(self) -> None:
        self.circuit = ActionPhysicalPredictionCircuit(2, action_dimensions=2)
    def fit_shared(self, episodes: list[Episode]) -> None:
        for episode in episodes:
            for index, observed in enumerate(episode.observations):
                self.circuit.observe(episode.entity_id, observed, action=episode.actions[index], context_id=episode.context_id, sensor_health=episode.health[index], learn_normal=True)
    def observe(self, episode: Episode, index: int, *, learn: bool = False, transfer: bool = True) -> ModelStep:
        del transfer
        key = (episode.entity_id, episode.context_id)
        before = self.circuit.states[key].learning_updates if key in self.circuit.states else 0
        report = self.circuit.observe(episode.entity_id, episode.observations[index], action=episode.actions[index], context_id=episode.context_id, sensor_health=episode.health[index], learn_normal=learn)
        return ModelStep(report.predicted, np.full(2, 0.1), report.surprise, report.learning_updates > before, report.sequence == 1)
    def resource_report(self) -> dict[str, Any]:
        persistent = 0
        transient = 0
        for state in self.circuit.states.values():
            persistent += state.transition.nbytes + 8
            transient += sum(array.nbytes for array in (state.fast, state.medium, state.slow, state.sensor_health))
            if state.previous is not None:
                transient += state.previous.nbytes
            if state.previous_action is not None:
                transient += state.previous_action.nbytes
        return {"persistent_state_bytes": int(persistent), "transient_state_bytes": int(transient)}


class P7Model(BenchmarkModel):
    name = "p7"
    def __init__(self, *, event_gated: bool = True, health_mask: bool = True, transfer_memory: bool = True, timescales: bool = True, action_taps: int = 3) -> None:
        self.event_gated = event_gated
        self.health_mask = health_mask
        self.transfer_memory = transfer_memory
        self.timescales = timescales
        self.circuit = EventPredictiveMemory(2, action_dimensions=2, action_taps=action_taps)
    def fit_shared(self, episodes: list[Episode]) -> None:
        features, targets, health = collect_features(self.circuit, episodes, "p7-shared")
        weights, variance, _ = fit_ridge(features, targets, health)
        if not self.timescales:
            dimensions = self.circuit.dimensions
            weights[1 + dimensions : 1 + 3 * dimensions] = 0.0
        self.circuit.shared_weights = weights
        self.circuit.shared_variance = variance
        self.circuit.shared_updates = 8
    def fit_adapters(self, episodes: list[Episode]) -> None:
        keys = sorted({(item.entity_id, item.context_id) for item in episodes})
        for key in keys:
            selected = [item for item in episodes if (item.entity_id, item.context_id) == key]
            features, targets, health = collect_features(self.circuit, selected, "p7-adapter")
            residual = targets - features @ self.circuit.shared_weights
            weights, variance, _ = fit_ridge(features, residual, health)
            if not self.timescales:
                dimensions = self.circuit.dimensions
                weights[1 + dimensions : 1 + 3 * dimensions] = 0.0
            self.circuit.open(*key, "adapter-fit")
            adapter = self.circuit.adapters[key]
            adapter.weights = weights
            adapter.residual_variance = variance
    def observe(self, episode: Episode, index: int, *, learn: bool = False, transfer: bool = True) -> ModelStep:
        health = episode.health[index] if self.health_mask else np.ones(2)
        transfer_from = None
        key = (episode.entity_id, episode.context_id)
        if transfer and self.transfer_memory and key not in self.circuit.adapters:
            candidates = [candidate for candidate in self.circuit.adapters if candidate[0] == episode.entity_id]
            if candidates:
                transfer_from = min(candidates)
        if not self.transfer_memory and episode.context_id in ("condition-2", "condition-3"):
            saved_shared = self.circuit.shared_weights.copy()
            self.circuit.shared_weights[:] = 0.0
        else:
            saved_shared = None
        report = self.circuit.observe(episode.entity_id, episode.observations[index], action=episode.actions[index], context_id=episode.context_id, session_id=episode.session_id, sensor_health=health, learn=learn, event_gated=self.event_gated, transfer_from=transfer_from)
        if saved_shared is not None:
            self.circuit.shared_weights = saved_shared
        return ModelStep(report.predicted, report.predicted_std, report.surprise, report.update_applied, report.warmup)
    def resource_report(self) -> dict[str, Any]:
        return self.circuit.resource_report()


class FeatureModel(BenchmarkModel):
    """Shared feature/state contract for conventional compact controls."""

    def __init__(self, *, action_taps: int = 3) -> None:
        self.tracker = EventPredictiveMemory(2, action_dimensions=2, action_taps=action_taps)
        self.shared_variance = np.ones(2) * 1e-4
        self.adapter_variance: dict[tuple[str, str], np.ndarray] = {}
        self.mismatch: dict[tuple[str, str], int] = {}

    def _transform(self, features: np.ndarray, key: tuple[str, str, str]) -> np.ndarray:
        del key
        return features

    def _predict(self, features: np.ndarray, key: tuple[str, str]) -> np.ndarray:
        raise NotImplementedError

    def _update(self, key: tuple[str, str], features: np.ndarray, residual: np.ndarray, health: np.ndarray) -> None:
        raise NotImplementedError

    def _fit_shared_batch(self, features: np.ndarray, targets: np.ndarray, health: np.ndarray) -> None:
        raise NotImplementedError

    def _fit_adapter_batch(
        self,
        key: tuple[str, str],
        features: np.ndarray,
        targets: np.ndarray,
        health: np.ndarray,
    ) -> None:
        raise NotImplementedError

    def _initialize_adapter(
        self,
        key: tuple[str, str],
        transfer_from: tuple[str, str] | None,
    ) -> None:
        raise NotImplementedError

    def _collect(
        self,
        episodes: list[Episode],
        prefix: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        features: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        health: list[np.ndarray] = []
        for episode in episodes:
            session_id = f"{prefix}-{episode.session_id}"
            session_key = (episode.entity_id, episode.context_id, session_id)
            self.tracker.open(*session_key)
            for index, observed in enumerate(episode.observations):
                if self.tracker.sessions[session_key].initialized:
                    raw = self.tracker.features(*session_key)
                    features.append(self._transform(raw, session_key))
                    targets.append(observed)
                    health.append(episode.health[index])
                self.tracker.observe(
                    episode.entity_id,
                    observed,
                    action=episode.actions[index],
                    context_id=episode.context_id,
                    session_id=session_id,
                    sensor_health=episode.health[index],
                )
        return np.asarray(features), np.asarray(targets), np.asarray(health)

    def fit_shared(self, episodes: list[Episode]) -> None:
        features, targets, health = self._collect(episodes, f"{self.name}-shared")
        self._fit_shared_batch(features, targets, health)
        residual = targets - np.asarray([self._predict_shared(row) for row in features])
        self.shared_variance = np.maximum(
            np.sum(health * residual**2, axis=0) / np.maximum(health.sum(axis=0), 1e-12),
            1e-4,
        )

    def _predict_shared(self, features: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_adapters(self, episodes: list[Episode]) -> None:
        keys = sorted({(item.entity_id, item.context_id) for item in episodes})
        for key in keys:
            selected = [item for item in episodes if (item.entity_id, item.context_id) == key]
            features, targets, health = self._collect(selected, f"{self.name}-adapter")
            self._fit_adapter_batch(key, features, targets, health)
            residual = targets - np.asarray([self._predict(row, key) for row in features])
            self.adapter_variance[key] = np.maximum(
                np.sum(health * residual**2, axis=0) / np.maximum(health.sum(axis=0), 1e-4),
                1e-4,
            )

    def _external_persistent_bytes(self) -> int:
        raise NotImplementedError

    def _external_transient_bytes(self) -> int:
        return 0

    def operation_report(self) -> dict[str, int]:
        return {"prediction_multiply_adds": 0, "update_multiply_adds": 0}

    def resource_report(self) -> dict[str, Any]:
        return {
            "persistent_state_bytes": int(self._external_persistent_bytes()),
            "transient_state_bytes": int(
                self.tracker.resource_report()["transient_state_bytes"]
                + self._external_transient_bytes()
            ),
            **self.operation_report(),
        }

    def observe(self, episode: Episode, index: int, *, learn: bool = False, transfer: bool = True) -> ModelStep:
        key = (episode.entity_id, episode.context_id)
        session_key = (*key, episode.session_id)
        self.tracker.open(*session_key)
        if key not in self.adapter_variance:
            transfer_from = None
            candidates = [candidate for candidate in self.adapter_variance if candidate[0] == key[0]]
            if transfer and candidates:
                transfer_from = min(candidates)
            self._initialize_adapter(key, transfer_from)
        observed = episode.observations[index]
        health = episode.health[index]
        if not self.tracker.sessions[session_key].initialized:
            self.tracker.observe(
                episode.entity_id,
                observed,
                action=episode.actions[index],
                context_id=episode.context_id,
                session_id=episode.session_id,
                sensor_health=health,
            )
            self.adapter_variance[key] = np.maximum(self.adapter_variance[key], 1e-4)
            return ModelStep(observed.copy(), np.sqrt(self.adapter_variance[key]), 0.0, False, True)

        raw = self.tracker.features(*session_key)
        features = self._transform(raw, session_key)
        predicted = self._predict(features, key)
        dropout = self.tracker.sessions[session_key].dropout_streak + (health <= 0)
        variance = np.maximum(self.adapter_variance[key] * (1.0 + 0.25 * dropout), 1e-4)
        residual = observed - predicted
        weighted = residual * health
        if np.any(health > 0):
            standardized = weighted[health > 0] / np.sqrt(variance[health > 0])
            surprise = float(np.sqrt(np.mean(standardized**2)))
        else:
            surprise = 0.0
        self.tracker.observe(
            episode.entity_id,
            observed,
            action=episode.actions[index],
            context_id=episode.context_id,
            session_id=episode.session_id,
            sensor_health=health,
        )
        updated = bool(learn and np.any(health > 0))
        if learn and np.any(health > 0):
            rate = 0.03 * health
            current_variance = self.adapter_variance[key]
            self.adapter_variance[key] = np.maximum(
                (1.0 - rate) * current_variance + rate * np.maximum(residual**2, 1e-4),
                1e-4,
            )
        if updated:
            self._update(key, features, residual, health)
        return ModelStep(predicted, np.sqrt(variance), surprise, updated, False)


class LinearModel(FeatureModel):
    """Equal-feature NLMS or forgetting-factor RLS with shared/local readouts."""

    def __init__(self, mode: str) -> None:
        if mode not in ("nlms", "rls"):
            raise ValueError("mode must be nlms or rls")
        self.name = mode
        self.mode = mode
        super().__init__()
        dimensions = self.tracker.feature_dimensions
        self.shared_weights = np.zeros((dimensions, 2))
        self.shared_covariance = np.eye(dimensions)
        self.adapters: dict[tuple[str, str], np.ndarray] = {}
        self.covariances: dict[tuple[str, str], np.ndarray] = {}

    def _predict_shared(self, features: np.ndarray) -> np.ndarray:
        return features @ self.shared_weights

    def _predict(self, features: np.ndarray, key: tuple[str, str]) -> np.ndarray:
        return features @ (self.shared_weights + self.adapters[key])

    def _fit_shared_batch(self, features: np.ndarray, targets: np.ndarray, health: np.ndarray) -> None:
        self.shared_weights, _, covariance = fit_ridge(features, targets, health)
        self.shared_covariance = covariance if self.mode == "rls" else np.zeros((0, 0))

    def _fit_adapter_batch(
        self,
        key: tuple[str, str],
        features: np.ndarray,
        targets: np.ndarray,
        health: np.ndarray,
    ) -> None:
        residual = targets - features @ self.shared_weights
        self.adapters[key], _, covariance = fit_ridge(features, residual, health)
        self.covariances[key] = covariance if self.mode == "rls" else np.zeros((0, 0))

    def _initialize_adapter(
        self,
        key: tuple[str, str],
        transfer_from: tuple[str, str] | None,
    ) -> None:
        if transfer_from is None:
            self.adapters[key] = np.zeros_like(self.shared_weights)
            self.covariances[key] = self.shared_covariance.copy()
            self.adapter_variance[key] = self.shared_variance.copy()
        else:
            self.adapters[key] = self.adapters[transfer_from].copy()
            self.covariances[key] = self.covariances[transfer_from].copy()
            self.adapter_variance[key] = self.adapter_variance[transfer_from].copy()

    def _update(self, key: tuple[str, str], features: np.ndarray, residual: np.ndarray, health: np.ndarray) -> None:
        weights = self.adapters[key]
        if self.mode == "nlms":
            denominator = 1e-4 + float(features @ features)
            weights *= 1.0 - 1e-5
            weights += 0.2 * np.outer(features, residual * health) / denominator
        else:
            covariance = self.covariances[key]
            projected = covariance @ features
            denominator = 0.995 + float(features @ projected)
            gain = projected / max(denominator, 1e-12)
            weights += np.outer(gain, residual * health)
            covariance -= np.outer(gain, features @ covariance)
            covariance /= 0.995
            covariance[:] = 0.5 * (covariance + covariance.T)
            eigenvalues = np.linalg.eigvalsh(covariance)
            if np.min(eigenvalues) < 1e-8 or np.max(eigenvalues) > 1e8:
                covariance[:] = self.shared_covariance.copy()
        norms = np.linalg.norm(weights, axis=0)
        weights /= np.maximum(1.0, norms / 25.0)

    def _external_persistent_bytes(self) -> int:
        total = self.shared_weights.nbytes + self.shared_covariance.nbytes + self.shared_variance.nbytes
        total += sum(weights.nbytes for weights in self.adapters.values())
        total += sum(covariance.nbytes for covariance in self.covariances.values())
        total += sum(variance.nbytes for variance in self.adapter_variance.values())
        return int(total)

    def operation_report(self) -> dict[str, int]:
        features = self.tracker.feature_dimensions
        prediction = features * 2
        update = features * 2 if self.mode == "nlms" else 3 * features * features + features * 2
        return {"prediction_multiply_adds": prediction, "update_multiply_adds": update}


class CompactNeuralModel(FeatureModel):
    """A two-layer tanh MLP with offline Adam and online local backpropagation."""

    name = "mlp"

    def __init__(self, hidden: int = 12) -> None:
        super().__init__()
        self.hidden = hidden
        rng = np.random.default_rng(1729)
        input_dimensions = self.tracker.feature_dimensions
        self.shared = {
            "w1": rng.normal(0.0, np.sqrt(1.0 / input_dimensions), (input_dimensions, hidden)),
            "b1": np.zeros(hidden),
            "w2": rng.normal(0.0, np.sqrt(1.0 / hidden), (hidden, 2)),
            "b2": np.zeros(2),
        }
        self.adapters: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    @staticmethod
    def _forward(parameters: dict[str, np.ndarray], features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(features @ parameters["w1"] + parameters["b1"])
        return hidden, hidden @ parameters["w2"] + parameters["b2"]

    def _predict_shared(self, features: np.ndarray) -> np.ndarray:
        return self._forward(self.shared, features)[1]

    def _predict(self, features: np.ndarray, key: tuple[str, str]) -> np.ndarray:
        return self._forward(self.adapters[key], features)[1]

    def _train(
        self,
        parameters: dict[str, np.ndarray],
        features: np.ndarray,
        targets: np.ndarray,
        health: np.ndarray,
        *,
        epochs: int,
        learning_rate: float,
    ) -> None:
        moments = {name: np.zeros_like(value) for name, value in parameters.items()}
        variance = {name: np.zeros_like(value) for name, value in parameters.items()}
        count = max(1, len(features))
        for step in range(1, epochs + 1):
            hidden, predicted = self._forward(parameters, features)
            error = (predicted - targets) * health / count
            gradients: dict[str, np.ndarray] = {}
            gradients["w2"] = hidden.T @ error
            gradients["b2"] = error.sum(axis=0)
            hidden_error = (error @ parameters["w2"].T) * (1.0 - hidden**2)
            gradients["w1"] = features.T @ hidden_error
            gradients["b1"] = hidden_error.sum(axis=0)
            for name, parameter in parameters.items():
                moments[name] = 0.9 * moments[name] + 0.1 * gradients[name]
                variance[name] = 0.999 * variance[name] + 0.001 * gradients[name] ** 2
                first = moments[name] / (1.0 - 0.9**step)
                second = variance[name] / (1.0 - 0.999**step)
                parameter -= learning_rate * first / (np.sqrt(second) + 1e-8)
                np.clip(parameter, -10.0, 10.0, out=parameter)

    def _fit_shared_batch(self, features: np.ndarray, targets: np.ndarray, health: np.ndarray) -> None:
        self._train(self.shared, features, targets, health, epochs=100, learning_rate=0.01)

    def _fit_adapter_batch(
        self,
        key: tuple[str, str],
        features: np.ndarray,
        targets: np.ndarray,
        health: np.ndarray,
    ) -> None:
        parameters = {name: value.copy() for name, value in self.shared.items()}
        self._train(parameters, features, targets, health, epochs=25, learning_rate=0.004)
        self.adapters[key] = parameters

    def _initialize_adapter(
        self,
        key: tuple[str, str],
        transfer_from: tuple[str, str] | None,
    ) -> None:
        source = self.shared if transfer_from is None else self.adapters[transfer_from]
        self.adapters[key] = {name: value.copy() for name, value in source.items()}
        self.adapter_variance[key] = (
            self.shared_variance.copy()
            if transfer_from is None
            else self.adapter_variance[transfer_from].copy()
        )

    def _update(self, key: tuple[str, str], features: np.ndarray, residual: np.ndarray, health: np.ndarray) -> None:
        parameters = self.adapters[key]
        x = features.reshape(1, -1)
        hidden, _predicted = self._forward(parameters, x)
        error = (-residual * health).reshape(1, -1)
        gradient_w2 = hidden.T @ error
        gradient_b2 = error.sum(axis=0)
        hidden_error = (error @ parameters["w2"].T) * (1.0 - hidden**2)
        gradient_w1 = x.T @ hidden_error
        gradient_b1 = hidden_error.sum(axis=0)
        for name, gradient in zip(
            ("w2", "b2", "w1", "b1"),
            (gradient_w2, gradient_b2, gradient_w1, gradient_b1),
            strict=True,
        ):
            parameters[name] -= 0.01 * gradient
            np.clip(parameters[name], -10.0, 10.0, out=parameters[name])

    def _external_persistent_bytes(self) -> int:
        total = sum(value.nbytes for value in self.shared.values()) + self.shared_variance.nbytes
        total += sum(
            value.nbytes
            for parameters in self.adapters.values()
            for value in parameters.values()
        )
        total += sum(value.nbytes for value in self.adapter_variance.values())
        return int(total)

    def operation_report(self) -> dict[str, int]:
        features = self.tracker.feature_dimensions
        return {
            "prediction_multiply_adds": features * self.hidden + self.hidden * 2,
            "update_multiply_adds": 3 * (features * self.hidden + self.hidden * 2),
        }


class CompactSpikingModel(LinearModel):
    """Fixed LIF reservoir with a local online linear readout."""

    name = "spiking"

    def __init__(self, neurons: int = 18) -> None:
        super().__init__("nlms")
        self.name = "spiking"
        self.neurons = neurons
        rng = np.random.default_rng(2718)
        input_dimensions = self.tracker.feature_dimensions
        self.input_weights = rng.normal(0.0, 0.35, (input_dimensions, neurons))
        recurrent = rng.normal(0.0, 0.12, (neurons, neurons))
        np.fill_diagonal(recurrent, 0.0)
        self.recurrent_weights = recurrent
        self.membranes: dict[tuple[str, str, str], np.ndarray] = {}
        self.shared_weights = np.zeros((neurons + 1, 2))
        self.shared_covariance = np.eye(neurons + 1)
        self.adapters = {}
        self.covariances = {}

    def _transform(self, features: np.ndarray, key: tuple[str, str, str]) -> np.ndarray:
        membrane = self.membranes.get(key, np.zeros(self.neurons))
        membrane = 0.82 * membrane + features @ self.input_weights + membrane @ self.recurrent_weights
        spikes = np.asarray(membrane >= 1.0, dtype=float)
        membrane = membrane * (1.0 - spikes)
        self.membranes[key] = membrane
        return np.concatenate((np.ones(1), spikes))

    def _external_transient_bytes(self) -> int:
        return int(sum(value.nbytes for value in self.membranes.values()))

    def _external_persistent_bytes(self) -> int:
        return int(
            super()._external_persistent_bytes()
            + self.input_weights.nbytes
            + self.recurrent_weights.nbytes
        )

    def operation_report(self) -> dict[str, int]:
        features = self.tracker.feature_dimensions
        return {
            "prediction_multiply_adds": features * self.neurons + self.neurons**2 + self.neurons * 2,
            "update_multiply_adds": (self.neurons + 1) * 2,
        }


def build_models(*, ablations: bool = True) -> dict[str, BenchmarkModel]:
    models: dict[str, BenchmarkModel] = {
        "persistence": PersistenceModel(),
        "p6": P6Model(),
        "nlms": LinearModel("nlms"),
        "rls": LinearModel("rls"),
        "mlp": CompactNeuralModel(),
        "spiking": CompactSpikingModel(),
        "p7": P7Model(),
    }
    if ablations:
        variants = {
            "p7_no_event_gate": P7Model(event_gated=False),
            "p7_no_health_mask": P7Model(health_mask=False),
            "p7_no_transfer": P7Model(transfer_memory=False),
            "p7_no_timescales": P7Model(timescales=False),
            "p7_no_action_delays": P7Model(action_taps=1),
        }
        for name, model in variants.items():
            model.name = name
        models.update(variants)
    return models


def process_episode(
    model: BenchmarkModel,
    episode: Episode,
    *,
    threshold: float | None,
    learn: bool = False,
    skip_before: int = 0,
) -> EvaluationAccumulator:
    result = EvaluationAccumulator()
    for index in range(len(episode.observations)):
        should_learn = learn and index < episode.adaptation_steps
        start = time.perf_counter_ns()
        step = model.observe(episode, index, learn=should_learn)
        result.latency_nanoseconds += time.perf_counter_ns() - start
        result.observations += 1
        if should_learn and np.any(episode.health[index] > 0):
            result.eligible += 1
            result.updates += int(step.update_applied)
        if step.warmup:
            continue
        health = episode.health[index]
        if not np.any(health > 0):
            continue
        residual = (episode.observations[index] - step.predicted) * health
        error = float(np.sqrt(np.mean(residual[health > 0] ** 2)))
        result.errors.append(error)
        if index < skip_before:
            continue
        if result.squared_error_by_channel is None:
            result.squared_error_by_channel = np.zeros(2)
            result.count_by_channel = np.zeros(2)
        result.squared_error += float(residual @ residual)
        result.error_count += int(health.sum())
        result.squared_error_by_channel += residual**2
        result.count_by_channel += health
        result.residuals.append(residual)
        result.health.append(health)
        result.surprises.append(step.surprise)
        result.deviations.append(bool(episode.deviation[index]))
        if threshold is not None:
            alarm = step.surprise > threshold
            if episode.deviation[index]:
                result.deviation_count += 1
                result.detected_deviations += int(alarm)
            else:
                result.normal_count += 1
                result.normal_alarms += int(alarm)
    return result


def merge_accumulators(target: EvaluationAccumulator, source: EvaluationAccumulator) -> None:
    target.squared_error += source.squared_error
    target.error_count += source.error_count
    if source.squared_error_by_channel is not None:
        if target.squared_error_by_channel is None:
            target.squared_error_by_channel = np.zeros(2)
            target.count_by_channel = np.zeros(2)
        target.squared_error_by_channel += source.squared_error_by_channel
        target.count_by_channel += source.count_by_channel
    target.normal_alarms += source.normal_alarms
    target.normal_count += source.normal_count
    target.detected_deviations += source.detected_deviations
    target.deviation_count += source.deviation_count
    target.updates += source.updates
    target.eligible += source.eligible
    target.observations += source.observations
    target.latency_nanoseconds += source.latency_nanoseconds
    target.residuals.extend(source.residuals)
    target.surprises.extend(source.surprises)
    target.deviations.extend(source.deviations)
    target.health.extend(source.health)
    target.errors.extend(source.errors)


def calibration_values(result: EvaluationAccumulator) -> tuple[float, np.ndarray, float]:
    rmse = float(np.sqrt(result.squared_error / max(result.error_count, 1)))
    if result.squared_error_by_channel is None:
        return rmse, np.ones(2), 0.0
    channel_rmse = np.sqrt(
        result.squared_error_by_channel / np.maximum(result.count_by_channel, 1)
    )
    threshold = float(np.quantile(result.surprises, 0.95)) if result.surprises else 0.0
    return rmse, np.maximum(channel_rmse, 1e-6), threshold


def summarize(
    result: EvaluationAccumulator,
    calibration_rmse: float,
    calibration_channel_rmse: np.ndarray,
) -> dict[str, Any]:
    coverage_scores: list[float] = []
    for residual, health in zip(result.residuals, result.health, strict=True):
        valid = health > 0
        coverage_scores.extend(
            (np.abs(residual[valid]) <= 1.96 * calibration_channel_rmse[valid]).tolist()
        )
    return {
        "rmse": float(np.sqrt(result.squared_error / max(result.error_count, 1))),
        "normalized_rmse": float(
            np.sqrt(result.squared_error / max(result.error_count, 1)) / max(calibration_rmse, 1e-9)
        ),
        "false_alarm_rate": result.normal_alarms / max(result.normal_count, 1),
        "missed_deviation_rate": 1.0 - result.detected_deviations / max(result.deviation_count, 1),
        "deviation_count": result.deviation_count,
        "normal_count": result.normal_count,
        "interval_95_coverage": float(np.mean(coverage_scores)) if coverage_scores else None,
        "calibration_coverage_error": (
            abs(float(np.mean(coverage_scores)) - 0.95) if coverage_scores else None
        ),
        "updates": result.updates,
        "eligible_learning_observations": result.eligible,
        "update_frequency": result.updates / max(result.eligible, 1),
        "latency_microseconds_per_observation": result.latency_nanoseconds / 1000.0 / max(result.observations, 1),
    }


def adaptation_samples(errors: list[float], threshold: float, window: int = 16) -> int | None:
    if len(errors) < window:
        return None
    rolling = [
        float(np.sqrt(np.mean(np.asarray(errors[index - window : index]) ** 2)))
        for index in range(window, len(errors) + 1)
    ]
    for index, value in enumerate(rolling):
        if value <= threshold:
            return index + 1
    return None


def rollout(
    model: BenchmarkModel,
    episode: Episode,
    start: int,
    horizon: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Open-loop rollout; predictions, never future truths, update rollout state."""

    rolling = copy.deepcopy(model)
    synthetic = copy.copy(episode)
    synthetic.observations = episode.observations.copy()
    synthetic.health = np.ones_like(episode.health)
    squared = np.zeros(horizon)
    counts = np.zeros(horizon)
    for offset in range(horizon):
        index = start + offset
        if index >= len(episode.observations):
            break
        probe = copy.deepcopy(rolling)
        predicted = probe.observe(episode, index).predicted
        synthetic.observations[index] = predicted
        rolling.observe(synthetic, index)
        health = episode.health[index]
        residual = (episode.observations[index] - predicted) * health
        squared[offset] = float(residual @ residual)
        counts[offset] = float(health.sum())
    return squared, counts


def run_model_seed(model: BenchmarkModel, seed: int, length: int = 256) -> dict[str, Any]:
    splits = make_synthetic_episodes(seed, length=length)
    model.fit_shared(splits["train"])
    model.fit_adapters(splits["train"])

    calibration = EvaluationAccumulator()
    for episode in splits["calibration"]:
        merge_accumulators(calibration, process_episode(model, episode, threshold=None))
    calibration_rmse, calibration_channel_rmse, threshold = calibration_values(calibration)

    split_results: dict[str, EvaluationAccumulator] = {}
    multi_squared = np.zeros(8)
    multi_counts = np.zeros(8)
    adaptation: list[int] = []

    for split_name in ("novel", "unseen", "retention", "deviation"):
        combined = EvaluationAccumulator()
        for episode in splits[split_name]:
            episode_start = copy.deepcopy(model)
            result = process_episode(
                model,
                episode,
                threshold=threshold,
                learn=split_name == "unseen",
                skip_before=episode.adaptation_steps if split_name == "unseen" else 0,
            )
            merge_accumulators(combined, result)
            if split_name == "unseen":
                samples = adaptation_samples(result.errors, calibration_rmse * 1.25)
                if samples is not None:
                    adaptation.append(samples)
            rollout_start = (
                episode.adaptation_steps
                if split_name == "unseen"
                else min(32, len(episode.observations) // 3)
            )
            rollout_model = episode_start
            for index in range(rollout_start):
                rollout_model.observe(
                    episode,
                    index,
                    learn=split_name == "unseen" and index < episode.adaptation_steps,
                )
            squared, counts = rollout(rollout_model, episode, rollout_start)
            multi_squared += squared
            multi_counts += counts
        split_results[split_name] = combined

    return {
        "model": model.name,
        "seed": seed,
        "threshold_normal_surprise_p95": threshold,
        "calibration_rmse": calibration_rmse,
        "calibration": summarize(calibration, calibration_rmse, calibration_channel_rmse),
        "splits": {
            name: summarize(result, calibration_rmse, calibration_channel_rmse)
            for name, result in split_results.items()
        },
        "adaptation_samples": {
            "values": adaptation,
            "median": float(np.median(adaptation)) if adaptation else None,
            "not_adapted_episodes": len(splits["unseen"]) - len(adaptation),
        },
        "retention_rmse_ratio": float(np.sqrt(
            (
                split_results["retention"].squared_error
                / max(split_results["retention"].error_count, 1)
            )
            / max(calibration.squared_error / max(calibration.error_count, 1), 1e-12)
        )),
        "multi_step_rmse_by_horizon": np.sqrt(
            multi_squared / np.maximum(multi_counts, 1)
        ).tolist(),
        "resources": model.resource_report(),
        "energy": "not_measured",
    }


def run_benchmark(
    *,
    seeds: tuple[int, ...] = (1, 7, 42),
    length: int = 256,
    ablations: bool = True,
    only: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    models = build_models(ablations=ablations)
    selected = only if only is not None else tuple(models)
    for name in selected:
        for seed in seeds:
            # Rebuild every run so no state or fitted parameter crosses seeds.
            model = build_models(ablations=ablations)[name]
            results.append(run_model_seed(model, seed, length=length))
    return {
        "schema": "machinepulse.p7-synthetic-benchmark",
        "version": 1,
        "configuration": {
            "seeds": list(seeds),
            "steps_per_training_episode": length,
            "models": list(selected),
            "normal_training_labels_only": True,
            "passive_data_causal_evidence": False,
            "energy": "not_measured",
        },
        "results": results,
    }
