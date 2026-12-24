import time

import pytest

from machinepulse_studio import StudioBackend
from machinepulse_studio.process import ProcessManager


def wait_for(predicate, timeout=3):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_studio_backend_uses_equipment_identity(tmp_path):
    backend = StudioBackend(tmp_path, real_time=False, equipment_id="motor-studio-123")
    backend.start("normal", 1)
    assert wait_for(lambda: backend.latest is not None)
    assert backend.equipment_id == "motor-studio-123"
    assert backend._edge.entity_id == "motor-studio-123"
    backend.close()


def test_studio_backend_displays_actual_seeded_telemetry(tmp_path):
    backend = StudioBackend(tmp_path, real_time=False)
    rows = []
    backend.on_telemetry = rows.append
    backend.start("normal", 7)
    assert wait_for(lambda: len(rows) >= 20)
    backend.pause()
    time.sleep(0.03)  # allow one already-processing sample to finish
    count = len(rows)
    time.sleep(0.05)
    assert len(rows) == count
    backend.resume()
    assert wait_for(lambda: len(rows) >= 60)
    assert rows[-1]["signals"]["speed"] is not None
    assert rows[-1]["source"] == "python_simulation"
    backend.reset()
    backend.emergency_stop()
    backend.close()


def test_studio_emergency_release_is_explicit(tmp_path):
    backend = StudioBackend(tmp_path, real_time=False)
    backend.start("normal", 1)
    assert wait_for(lambda: backend.latest is not None)
    backend.emergency_stop()
    with pytest.raises(RuntimeError):
        backend.release_emergency_stop()
    backend.release_emergency_stop(confirmed=True)
    backend.close()


class FakePopen:
    def __init__(self, argv, **kwargs):
        self.argv, self.kwargs = argv, kwargs
        self.stdout = []
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.terminated:
            self.returncode = 0
        return self.returncode or 0

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.terminated = True


def test_process_manager_uses_no_shell_and_stops_only_owned_process():
    created = []

    def factory(argv, **kwargs):
        process = FakePopen(argv, **kwargs)
        created.append(process)
        return process

    manager = ProcessManager(popen_factory=factory)
    manager.start("gazebo", ("gz", "sim", "world.sdf"))
    assert created[0].kwargs["shell"] is False
    manager.stop("gazebo")
    assert created[0].terminated
    with pytest.raises(ValueError):
        manager.start("bad name", ("x",))


def test_gazebo_command_is_fixed_and_uses_dedicated_domain(tmp_path):
    backend = StudioBackend(tmp_path)
    created = []
    backend.processes._popen_factory = lambda argv, **kwargs: created.append((argv, kwargs)) or FakePopen(argv, **kwargs)
    backend.launch_gazebo()
    command = created[0][0]
    assert command[:2] == ("wsl.exe", "-d")
    assert "ROS_DOMAIN_ID=74" in command[-1]
    assert "machinepulse_ros" in command[-1]
    backend.close()
