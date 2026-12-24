"""P6 resource, checkpoint, and CPU-latency measurement."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .p6_physical_adapter import P6EquipmentMemory


def main():
    output = Path(r"C:\Users\My PC\NeuroLab\worktrees\PulseTech-P6\reports\p6-resources")
    output.mkdir(parents=True, exist_ok=True)
    memory = P6EquipmentMemory(6, 2, memory_root=output / "memory")
    for index in range(100):
        equipment_id = f"equipment-{index}"
        sensory = np.linspace(0.1, 0.6, 6)
        action = np.array([0.5, 0.2])
        memory.process(equipment_id, sensory, action=action, context_id="default", learn_normal=True)
        sensory = sensory + 0.01
        memory.process(equipment_id, sensory, action=action, context_id="default", learn_normal=True)
        memory.save(equipment_id)

    checkpoint = output / "memory" / "equipment-0" / "default.json"
    checkpoint_bytes = checkpoint.stat().st_size
    starts = time.perf_counter()
    for index in range(1000):
        memory.process(
            f"latency-{index % 10}",
            np.linspace(0.1, 0.6, 6),
            action=np.array([0.5, 0.2]),
            context_id="default",
        )
    elapsed = time.perf_counter() - starts

    report = {
        "environment": "CPU-only Windows Python",
        "equipment_checkpoint_bytes": checkpoint_bytes,
        "sensory_dimensions": 6,
        "action_dimensions": 2,
        "transition_matrix_float32_bytes": (6 + 2) * 6 * 4,
        "fast_medium_slow_float32_bytes": 6 * 3 * 4,
        "sensor_health_float32_bytes": 6 * 4,
        "previous_state_float32_bytes": 6 * 4,
        "previous_action_float32_bytes": 2 * 4,
        "1000_observations_seconds": elapsed,
        "mean_observation_ms": elapsed / 1000 * 1000,
        "equipment_count_measured": 100,
        "energy_claim": "not_measured",
    }
    (output / "p6_resources.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
