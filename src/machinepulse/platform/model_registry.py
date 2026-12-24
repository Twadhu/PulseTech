"""Interchangeable P8 model registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class DiagnosticModel(Protocol):
    name: str
    def predict(self, features: dict[str, float]) -> dict[str, object]:
        ...


@dataclass(frozen=True)
class ModelRegistration:
    name: str
    version: str
    kind: str
    authoritative: bool
    description: str


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[tuple[str, str], ModelRegistration] = {}

    def register(self, registration: ModelRegistration) -> None:
        if not registration.name or not registration.version:
            raise ValueError("model name and version are required")
        key = (registration.name, registration.version)
        if key in self._models:
            raise ValueError("model version already registered")
        self._models[key] = registration

    def get(self, name: str, version: str) -> ModelRegistration:
        try:
            return self._models[(name, version)]
        except KeyError as exc:
            raise KeyError(f"unknown model: {name}@{version}") from exc

    def list(self) -> tuple[ModelRegistration, ...]:
        return tuple(self._models[key] for key in sorted(self._models))
