"""Machine-specific adaptive shadow diagnostics using the shared NeuroCore runtime."""

from __future__ import annotations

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

    def __init__(self, labels: Sequence[str], *, seed: int = 0) -> None:
        self.labels = tuple(labels)
        self.associator = SpikingPatternAssociator(self.labels, seed=seed)
        self._last_signatures: dict[tuple[str, str], tuple[float, ...]] = {}

    def infer(self, entity_id: str, context_id: str, signature: Sequence[float]) -> AdaptiveDiagnostic:
        self._last_signatures[(entity_id, context_id)] = tuple(float(value) for value in signature)
        result = self.associator.observe(entity_id, signature, context_id=context_id)
        return AdaptiveDiagnostic(entity_id, context_id, result.label, result.probabilities, result.spikes)

    def learn(self, entity_id: str, context_id: str, signature: Sequence[float], label: str, *, verified: bool = False) -> AdaptiveDiagnostic:
        if label not in self.labels:
            raise ValueError("unknown diagnostic teacher label")
        result = self.associator.observe(
            entity_id, signature, context_id=context_id,
            label=label, learn=True, trusted=verified,
        )
        return AdaptiveDiagnostic(entity_id, context_id, result.label, result.probabilities, result.spikes)

    def verify_maintenance(self, entity_id: str, context_id: str, label: str, *, verified: bool = False) -> AdaptiveDiagnostic:
        try:
            signature = self._last_signatures[(entity_id, context_id)]
        except KeyError as exc:
            raise ValueError("no observed signature is available for this entity/context") from exc
        return self.learn(entity_id, context_id, signature, label, verified=verified)
