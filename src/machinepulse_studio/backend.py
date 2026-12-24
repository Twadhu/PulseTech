"""Asynchronous Studio backend using only actual Edge telemetry."""

from __future__ import annotations

import shlex
import threading
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any

from machinepulse import MachinePulseEdge
from machinepulse.experiments import export_csv, export_json, run_suite
from machinepulse.simulation import SCENARIOS, MotorSimulator

from .process import ProcessManager


def windows_to_wsl(path: Path) -> str:
    value = PureWindowsPath(path)
    if not value.is_absolute() or not value.drive:
        raise ValueError("an absolute Windows path is required")
    return "/mnt/" + value.drive[0].lower() + "/" + "/".join(value.parts[1:])


class StudioBackend:
    def __init__(
        self,
        repository_root: str | Path,
        *,
        real_time: bool = True,
        equipment_id: str = "motor-studio-default",
    ) -> None:
        self.repository_root = Path(repository_root).resolve()
        self.real_time = bool(real_time)
        if not equipment_id:
            raise ValueError("equipment_id is required")
        self.equipment_id = equipment_id
        self.on_telemetry: Callable[[dict[str, Any]], None] | None = None
        self.on_log: Callable[[str, str], None] | None = None
        self.on_state: Callable[[str], None] | None = None
        self.on_experiment: Callable[[dict[str, Any]], None] | None = None
        self.processes = ProcessManager(self._log)
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self._reset = threading.Event()
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._experiment_thread: threading.Thread | None = None
        self._scenario = "normal"
        self._seed = 1
        self._simulator: MotorSimulator | None = None
        self._edge: MachinePulseEdge | None = None
        self.latest: dict[str, Any] | None = None
        self.last_experiment: dict[str, Any] | None = None

    def _log(self, name: str, line: str) -> None:
        if self.on_log:
            self.on_log(name, line)

    def _state(self, state: str) -> None:
        if self.on_state:
            self.on_state(state)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _new_run(self) -> None:
        self._simulator = MotorSimulator(self._scenario, self._seed)
        self._edge = MachinePulseEdge(
            seed=self._seed,
            entity_id=self.equipment_id,
        )
        self._reset.clear()

    def start(self, scenario: str = "normal", seed: int = 1) -> None:
        if scenario not in SCENARIOS or isinstance(seed, bool) or not 1 <= seed <= 999999:
            raise ValueError("invalid scenario or seed")
        if self.running:
            raise RuntimeError("simulation is already running")
        self._scenario, self._seed = scenario, int(seed)
        self._stop.clear()
        self._resume.set()
        self._new_run()
        self._thread = threading.Thread(target=self._run, name="machinepulse-simulation", daemon=True)
        self._thread.start()
        self._state("running")

    def _run(self) -> None:
        assert self._simulator is not None and self._edge is not None
        frames = self._simulator.frames()
        while not self._stop.is_set():
            if self._reset.is_set():
                self._new_run()
                frames = self._simulator.frames()
                self._log("simulation", "reset completed")
            self._resume.wait()
            if self._stop.is_set():
                break
            try:
                frame = next(frames)
                assert self._edge is not None
                telemetry = self._edge.process(frame.sample)
            except StopIteration:
                self._state("completed")
                break
            except Exception as exc:  # noqa: BLE001 - thread boundary must report and stop cleanly
                self._log("simulation", f"error: {exc}")
                self._state("error")
                break
            self.latest = telemetry
            if self.on_telemetry:
                self.on_telemetry(dict(telemetry))
            if self.real_time and self._stop.wait(self._simulator.dt_s):
                break
        self._state("stopped" if self._stop.is_set() else "idle")

    def pause(self) -> None:
        self._resume.clear()
        self._state("paused")

    def resume(self) -> None:
        self._resume.set()
        self._state("running")

    def reset(self) -> None:
        if not self.running:
            self._new_run()
        else:
            self._reset.set()
        self.latest = None
        self._resume.set()

    def emergency_stop(self) -> None:
        if self._edge and self._simulator:
            self._edge.emergency_stop()
            self._simulator.emergency_stop()
            self._log("safety", "simulation emergency stop requested")

    def release_emergency_stop(self, *, confirmed: bool = False) -> None:
        if not confirmed:
            raise RuntimeError("release requires explicit confirmation")
        if self._edge and self._simulator:
            now = self._simulator.time_s
            self._edge.clear_emergency_stop(now, confirmed=True)
            self._simulator.release_emergency_stop(confirmed=True)
            self._log("safety", "emergency stop explicitly released")

    def launch_gazebo(self) -> None:
        """Launch the checked-in ROS package in isolated simulation namespace/domain."""

        root = windows_to_wsl(self.repository_root)
        workspace = f"{root}/ros2_ws"
        python_path = f"{root}/src:{root}/../NeuroCore/src:{root}/.venv-wsl/lib/python3.12/site-packages"
        script = f"export ROS_DOMAIN_ID=74 ROS_LOCALHOST_ONLY=1 PYTHONPATH={shlex.quote(python_path)}; source /opt/ros/jazzy/setup.bash; cd {shlex.quote(workspace)}; if [[ -f install/setup.bash ]]; then source install/setup.bash; else colcon build --symlink-install --packages-select machinepulse_ros && source install/setup.bash; fi; exec ros2 launch machinepulse_ros drive.launch.py"
        self.processes.start("gazebo", ("wsl.exe", "-d", "Ubuntu-24.04", "--exec", "bash", "-lc", script))

    def start_experiment(self, scenario: str | None = None) -> None:
        if self._experiment_thread and self._experiment_thread.is_alive():
            raise RuntimeError("experiment is already running")
        selected = scenario or self._scenario
        if selected not in SCENARIOS:
            raise ValueError("unknown experiment scenario")

        def work() -> None:
            report = run_suite(tuple(range(1, 11)), (selected,))
            self.last_experiment = report
            self._log("experiment", f"completed {len(report['runs'])} Python-simulation runs")
            if self.on_experiment:
                self.on_experiment(report)

        self._experiment_thread = threading.Thread(target=work, name="machinepulse-experiment", daemon=True)
        self._experiment_thread.start()

    def export_experiment(self, stem: str | Path) -> tuple[Path, Path]:
        if self.last_experiment is None:
            raise RuntimeError("no actual experiment result is available")
        target = Path(stem)
        return export_json(self.last_experiment, target.with_suffix(".json")), export_csv(self.last_experiment, target.with_suffix(".csv"))

    def close(self) -> None:
        self._stop.set()
        self._resume.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.processes.stop_all()
