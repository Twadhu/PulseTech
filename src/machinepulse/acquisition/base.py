"""Future hardware adapters implement this protocol; no driver is included."""

from collections.abc import Iterator
from typing import Protocol

from ..contracts import MotorSample


class SensorSource(Protocol):
    def samples(self) -> Iterator[MotorSample]:
        """Yield timed samples in acquisition order."""
        ...
