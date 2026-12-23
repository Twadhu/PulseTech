"""Owned-process management adapted from NeuroSafe's narrow Studio process rules."""

from __future__ import annotations

import os
import re
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass


@dataclass
class ManagedProcess:
    name: str
    popen: subprocess.Popen[str]


class ProcessManager:
    """Start and stop only this instance's processes, never system-wide matches."""

    def __init__(self, on_log: Callable[[str, str], None] | None = None, *, popen_factory=subprocess.Popen) -> None:
        self.on_log = on_log
        self._popen_factory = popen_factory
        self._processes: dict[str, ManagedProcess] = {}
        self._lock = threading.RLock()

    @property
    def processes(self) -> dict[str, ManagedProcess]:
        with self._lock:
            return dict(self._processes)

    def start(self, name: str, argv: Sequence[str], *, cwd: str | None = None, env: Mapping[str, str] | None = None) -> ManagedProcess:
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,48}", name):
            raise ValueError("invalid process name")
        if not argv or any(not isinstance(part, str) or not part or "\x00" in part for part in argv):
            raise ValueError("argv must contain non-empty safe strings")
        if env and any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) for key in env):
            raise ValueError("environment keys must be UPPER_SNAKE")
        with self._lock:
            current = self._processes.get(name)
            if current and current.popen.poll() is None:
                raise RuntimeError(f"process {name} is already running")
            options = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            environment = None if env is None else {**os.environ, **env}
            popen = self._popen_factory(tuple(argv), cwd=cwd, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", shell=False, **options)
            managed = ManagedProcess(name, popen)
            self._processes[name] = managed
        threading.Thread(target=self._reader, args=(managed,), name=f"machinepulse-{name}", daemon=True).start()
        self._log(name, "started")
        return managed

    def _reader(self, managed: ManagedProcess) -> None:
        try:
            if managed.popen.stdout:
                for line in managed.popen.stdout:
                    self._log(managed.name, line.rstrip())
        except (OSError, ValueError) as exc:
            self._log(managed.name, f"output error: {exc}")
        finally:
            self._log(managed.name, f"exited with code {managed.popen.wait()}")

    def _log(self, name: str, line: str) -> None:
        if self.on_log:
            try:
                self.on_log(name, line)
            except Exception:  # noqa: BLE001 - callbacks cannot interrupt process cleanup
                return

    def stop(self, name: str, timeout: float = 5.0) -> bool:
        with self._lock:
            managed = self._processes.get(name)
        if managed is None or managed.popen.poll() is not None:
            return True
        managed.popen.terminate()
        try:
            managed.popen.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            managed.popen.kill()
        try:
            managed.popen.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            return False
        return True

    def stop_all(self) -> bool:
        with self._lock:
            names = list(self._processes)
        return all(self.stop(name) for name in reversed(names))
