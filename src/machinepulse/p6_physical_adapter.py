"""MachinePulse P6 adapter over the independent NeuroCore P6 circuit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neurocore import (
    ActionPhysicalPredictionCircuit,
    load_runtime_checkpoint,
    save_runtime_checkpoint,
)


@dataclass(frozen=True)
class P6PhysicalEvidence:
    equipment_id: str
    context_id: str
    predicted: tuple[float, ...]
    observed: tuple[float, ...]
    prediction_error: float
    surprise: float
    persistent_deviation: bool
    sensor_health: tuple[float, ...]
    sequence: int
    learning_updates: int
    shadow_only: bool = True


class P6EquipmentMemory:
    def __init__(
        self,
        dimensions: int,
        action_dimensions: int,
        *,
        memory_root: str | Path,
    ) -> None:
        self.circuit = ActionPhysicalPredictionCircuit(
            dimensions=dimensions,
            action_dimensions=action_dimensions,
        )
        self.memory_root = Path(memory_root)
        self.memory_root.mkdir(parents=True, exist_ok=True)

    def _path(self, equipment_id: str, context_id: str) -> Path:
        safe_equipment = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in equipment_id
        )
        safe_context = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in context_id
        )
        return self.memory_root / safe_equipment / f"{safe_context}.json"

    def process(
        self,
        equipment_id: str,
        sensory: object,
        *,
        action: object | None = None,
        context_id: str = "default",
        sensor_health: object | None = None,
        learn_normal: bool = False,
    ) -> P6PhysicalEvidence:
        result = self.circuit.observe(
            equipment_id,
            sensory,
            action=action,
            context_id=context_id,
            sensor_health=sensor_health,
            learn_normal=learn_normal,
        )
        return P6PhysicalEvidence(
            equipment_id=result.entity_id,
            context_id=result.context_id,
            predicted=tuple(float(value) for value in result.predicted),
            observed=tuple(float(value) for value in result.observed),
            prediction_error=result.prediction_error,
            surprise=result.surprise,
            persistent_deviation=result.persistent_deviation,
            sensor_health=tuple(float(value) for value in result.sensor_health),
            sequence=result.sequence,
            learning_updates=result.learning_updates,
        )

    def save(self, equipment_id: str, context_id: str = "default") -> Path:
        checkpoint = self.circuit.checkpoint(equipment_id, context_id)
        path = self._path(equipment_id, context_id)
        save_runtime_checkpoint(path, checkpoint)
        return path

    def load(self, equipment_id: str, context_id: str = "default") -> Path:
        path = self._path(equipment_id, context_id)
        if not path.exists():
            raise FileNotFoundError(path)
        checkpoint = load_runtime_checkpoint(path)
        self.circuit.restore(checkpoint)
        return path

    def rollback(
        self,
        equipment_id: str,
        context_id: str = "default",
    ) -> Path:
        path = self._path(equipment_id, context_id)
        if not path.exists():
            raise FileNotFoundError(path)
        return self.load(equipment_id, context_id)
