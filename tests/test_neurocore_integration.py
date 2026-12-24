import pytest

from machinepulse import MachinePulseEdge
from machinepulse.neurocore_adapter import MachinePulseNeuroCoreAdapter
from machinepulse.simulation import MotorSimulator


def test_edge_adaptive_shadow_and_verified_maintenance():
    edge = MachinePulseEdge(adaptive=True, entity_id="motor-a", warmup_s=0.0)
    frame = next(iter(MotorSimulator("normal", 1).frames()))
    result = edge.process(frame.sample)
    assert result["adaptive_neurocore"]["entity_id"] == "motor-a"
    with pytest.raises(ValueError, match="trusted"):
        edge.record_maintenance("normal", verified=False)
    edge.record_maintenance("normal", verified=True)
    disabled = MachinePulseEdge(adaptive=False, warmup_s=0.0).process(frame.sample)
    assert disabled["adaptive_neurocore"] is None


def test_machine_adapter_keeps_entity_and_load_memories_independent():
    adapter = MachinePulseNeuroCoreAdapter(("normal", "fault"))
    with pytest.raises(ValueError, match="no observed"):
        adapter.verify_maintenance("a", "load-0", "normal", verified=True)
    for _ in range(30):
        adapter.learn("a", "load-0", (0.9, 0.1), "normal", verified=True)
        adapter.learn("a", "load-0", (0.1, 0.9), "fault", verified=True)
    assert adapter.infer("a", "load-0", (0.1, 0.9)).label == "fault"
    assert adapter.infer("b", "load-0", (0.1, 0.9)).label is None
    assert adapter.infer("a", "load-1", (0.1, 0.9)).label is None


def test_p3_machine_adapter_uses_bounded_history_and_verified_reward():
    adapter = MachinePulseNeuroCoreAdapter(("normal", "fault"), architecture="p3")
    normal = ((0.8, 0.2), (0.9, 0.1), (0.8, 0.2))
    fault = tuple(reversed(normal))
    for _ in range(15):
        for signature in normal:
            adapter.learn("a", "load-0", signature, "normal", verified=True)
        for signature in fault:
            adapter.learn("a", "load-0", signature, "fault", verified=True)
    for signature in fault:
        result = adapter.infer("a", "load-0", signature)
    assert result.label == "fault"
    assert len(adapter._histories[("a", "load-0")]) == adapter.temporal_window
    with pytest.raises(ValueError, match="trusted"):
        adapter.learn("a", "load-0", normal[0], "normal", verified=False)
