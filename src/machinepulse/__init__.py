"""MachinePulse AI 2.0 industrial monitoring foundation."""

from .contracts import MotorSample
from .diagnostics import DiagnosticEngine, DiagnosticResult
from .edge import MachinePulseEdge

__version__ = "0.1.0"
__all__ = ["DiagnosticEngine", "DiagnosticResult", "MachinePulseEdge", "MotorSample"]
