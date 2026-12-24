"""Static P7 resource estimation; no measured energy claim."""

from __future__ import annotations


def estimate_resource_model(
    *,
    sensory_dimensions: int,
    action_dimensions: int,
    hidden_neurons: int,
    fixed_point_bytes: int = 2,
) -> dict:
    transition_weights = (sensory_dimensions + action_dimensions) * sensory_dimensions
    dense_hidden_weights = sensory_dimensions * hidden_neurons + hidden_neurons * sensory_dimensions
    state_memory = sensory_dimensions * 3 * fixed_point_bytes
    sensor_health = sensory_dimensions * fixed_point_bytes
    intermediate = hidden_neurons * fixed_point_bytes
    event_queue = 64
    checkpoint_bytes = (transition_weights + dense_hidden_weights + sensory_dimensions * 3 + sensor_health) * fixed_point_bytes
    return {
        "float32_weight_bytes": (transition_weights + dense_hidden_weights) * 4,
        "fixed_point_weight_bytes": (transition_weights + dense_hidden_weights) * fixed_point_bytes,
        "state_memory_bytes": state_memory,
        "sensor_health_bytes": sensor_health,
        "intermediate_buffer_bytes": intermediate,
        "event_queue_slots": event_queue,
        "estimated_checkpoint_bytes": checkpoint_bytes,
        "energy_claim": "not_measured",
    }
