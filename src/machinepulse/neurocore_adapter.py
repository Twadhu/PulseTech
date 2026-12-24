"""Machine-specific adaptive shadow diagnostics using the shared NeuroCore runtime."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from neurocore.learning import SpikingPatternAssociator


@dataclass(frozen=True)
class AdaptiveDiagnostic:
    entity_id: str
    context_id: str
    label: str | None
    probabilities: dict[str, float]
    spikes: dict[str, int]


class MachinePulseNeuroCoreAdapter:
    """Stores signatures in entity/load-local memories; never approves compensation."""

    def __init__(
        self, labels: Sequence[str], *, seed: int = 0, architecture: str = "p2",
        temporal_window: int = 4, temporal_config=None,
    ) -> None:
        self.labels = tuple(labels)
        if architecture not in {"p2", "p3"}:
            raise ValueError("architecture must be 'p2' or 'p3'")
        if temporal_window < 1:
            raise ValueError("temporal_window must be positive")
        self.architecture = architecture
        if architecture == "p3":
            from neurocore.learning import TemporalPatternAssociator
            self.associator = TemporalPatternAssociator(self.labels, seed=seed, config=temporal_config)
        else:
            self.associator = SpikingPatternAssociator(self.labels, seed=seed)
        self.temporal_window = temporal_window
        self._histories: dict[tuple[str, str], deque] = {}
        self._last_signatures: dict[tuple[str, str], tuple[float, ...]] = {}

    def _record(self, entity_id: str, context_id: str, signature: Sequence[float]):
        key = (entity_id, context_id)
        clean = tuple(float(value) for value in signature)
        self._last_signatures[key] = clean
        history = self._histories.setdefault(key, deque(maxlen=self.temporal_window))
        history.append(clean)
        return list(history) if self.architecture == "p3" else clean

    def infer(self, entity_id: str, context_id: str, signature: Sequence[float]) -> AdaptiveDiagnostic:
        values = self._record(entity_id, context_id, signature)
        result = self.associator.observe(entity_id, values, context_id=context_id)
        return AdaptiveDiagnostic(entity_id, context_id, result.label, result.probabilities, result.spikes)

    def learn(self, entity_id: str, context_id: str, signature: Sequence[float], label: str, *, verified: bool = False) -> AdaptiveDiagnostic:
        if label not in self.labels:
            raise ValueError("unknown diagnostic teacher label")
        values = self._record(entity_id, context_id, signature)
        result = self.associator.observe(
            entity_id, values, context_id=context_id,
            label=label, learn=True, trusted=verified,
        )
        return AdaptiveDiagnostic(entity_id, context_id, result.label, result.probabilities, result.spikes)

    def verify_maintenance(self, entity_id: str, context_id: str, label: str, *, verified: bool = False) -> AdaptiveDiagnostic:
        try:
            key = (entity_id, context_id)
            values = list(self._histories[key]) if self.architecture == "p3" else self._last_signatures[key]
        except KeyError as exc:
            raise ValueError("no observed signature is available for this entity/context") from exc
        if label not in self.labels:
            raise ValueError("unknown diagnostic teacher label")
        result = self.associator.observe(
            entity_id, values, context_id=context_id,
            label=label, learn=True, trusted=verified,
        )
        return AdaptiveDiagnostic(entity_id, context_id, result.label, result.probabilities, result.spikes)
