from neurocore import load_runtime_checkpoint

from machinepulse.p6_physical_adapter import P6EquipmentMemory


def test_p6_equipment_identity_is_isolated(tmp_path):
    memory = P6EquipmentMemory(3, 2, memory_root=tmp_path)
    a = memory.process("motor-a", [0.1, 0.2, 0.3], action=[0.5, 0.2])
    b = memory.process("motor-b", [0.8, 0.7, 0.6], action=[0.2, 0.8])
    assert a.equipment_id == "motor-a"
    assert b.equipment_id == "motor-b"
    assert a.shadow_only and b.shadow_only


def test_p6_checkpoint_save_load_and_sensor_health(tmp_path):
    memory = P6EquipmentMemory(3, 2, memory_root=tmp_path)
    memory.process("motor-a", [0.1, 0.2, 0.3], action=[0.5, 0.2], learn_normal=True)
    evidence = memory.process(
        "motor-a",
        [0.2, 0.3, 0.4],
        action=[0.6, 0.3],
        sensor_health=[1.0, 1.0, 0.0],
        learn_normal=True,
    )
    path = memory.save("motor-a")
    checkpoint = load_runtime_checkpoint(path)
    assert checkpoint["entity_id"] == "motor-a"
    assert evidence.sensor_health == (1.0, 1.0, 0.0)

    restored = P6EquipmentMemory(3, 2, memory_root=tmp_path)
    restored.load("motor-a")
    after = restored.process("motor-a", [0.3, 0.4, 0.5], action=[0.7, 0.4])
    assert after.sequence == 3
