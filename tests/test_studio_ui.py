import os
import time

import pytest

PySide6 = pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from machinepulse_studio import StudioBackend
from machinepulse_studio.ui import MachinePulseWindow


def test_studio_launches_and_displays_real_simulation_telemetry(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    backend = StudioBackend(tmp_path, real_time=False)
    window = MachinePulseWindow(backend)
    window.show()
    window.start()
    end = time.monotonic() + 5
    while time.monotonic() < end and window.values["speed"].text() == "unavailable":
        app.processEvents()
        time.sleep(0.01)
    assert window.values["speed"].text() != "unavailable"
    assert backend.latest["source"] == "python_simulation"
    window.close()
    app.processEvents()
