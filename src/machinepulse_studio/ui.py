"""Simple PySide6 Studio. Values change only when actual backend telemetry arrives."""

from __future__ import annotations

import queue
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from machinepulse.simulation import SCENARIOS

from .backend import StudioBackend


class MachinePulseWindow(QMainWindow):
    def __init__(self, backend: StudioBackend) -> None:
        super().__init__()
        self.backend = backend
        self._events: queue.Queue[tuple[str, object]] = queue.Queue()
        backend.on_telemetry = lambda data: self._events.put(("telemetry", data))
        backend.on_log = lambda name, line: self._events.put(("log", f"{name}: {line}"))
        backend.on_state = lambda state: self._events.put(("state", state))
        backend.on_experiment = lambda report: self._events.put(("experiment", report))
        self.setWindowTitle("MachinePulse AI 2.0 — PulseTech")
        self.resize(1050, 760)
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        heading = QLabel("MachinePulse AI 2.0")
        heading.setStyleSheet("font-size: 24px; font-weight: 600; color: #16324f")
        layout.addWidget(heading)
        subtitle = QLabel("Simulation-first industrial monitoring • NeuroCore intelligence • Independent SafetyGate")
        layout.addWidget(subtitle)
        equipment = QLabel(f"Equipment ID: {backend.equipment_id}")
        equipment.setStyleSheet("font-weight: 600")
        layout.addWidget(equipment)

        controls = QGroupBox("Control")
        control_layout = QHBoxLayout(controls)
        self.scenario = QComboBox()
        self.scenario.addItems(SCENARIOS)
        self.seed = QSpinBox()
        self.seed.setRange(1, 999999)
        control_layout.addWidget(QLabel("Injected scenario"))
        control_layout.addWidget(self.scenario)
        control_layout.addWidget(QLabel("Seed"))
        control_layout.addWidget(self.seed)
        for text, callback in (("Start simulation", self.start), ("Launch Gazebo", self.launch_gazebo), ("Pause", self.backend.pause), ("Resume", self.backend.resume), ("Reset", self.reset), ("Stop owned processes", self.stop_processes)):
            button = QPushButton(text)
            button.clicked.connect(callback)
            control_layout.addWidget(button)
        layout.addWidget(controls)
        safety_controls = QHBoxLayout()
        stop = QPushButton("Simulation emergency stop")
        stop.setStyleSheet("background: #a61b1b; color: white; font-weight: 600")
        stop.clicked.connect(self.backend.emergency_stop)
        release = QPushButton("Explicitly release emergency stop")
        release.clicked.connect(lambda: self.backend.release_emergency_stop(confirmed=True))
        safety_controls.addWidget(stop)
        safety_controls.addWidget(release)
        self.state = QLabel("State: idle • Local backend: ready")
        safety_controls.addWidget(self.state)
        layout.addLayout(safety_controls)

        monitoring = QGroupBox("Live monitoring")
        form = QFormLayout(monitoring)
        self.values: dict[str, QLabel] = {}
        fields = (("speed", "Speed (rad/s)"), ("current", "Current (A)"), ("voltage", "Voltage (V)"), ("temperature", "Temperature (°C)"), ("vibration", "Vibration (g)"), ("health", "Machine health"), ("fault", "Detected fault"), ("confidence", "Diagnostic confidence"), ("prediction", "Prediction status"), ("compensation", "Active compensation"), ("safety", "Safety decision and reason"))
        for key, label in fields:
            value = QLabel("unavailable")
            value.setWordWrap(True)
            self.values[key] = value
            form.addRow(label, value)
        layout.addWidget(monitoring)

        neural_box = QGroupBox("NeuroCore intelligence")
        neural_layout = QFormLayout(neural_box)
        self.neural = QLabel("No neural result yet")
        self.neural.setWordWrap(True)
        neural_layout.addRow("Populations, spikes and adaptation", self.neural)
        self.hypotheses = QLabel("No supported fault hypotheses")
        self.hypotheses.setWordWrap(True)
        neural_layout.addRow("Selected hypotheses", self.hypotheses)
        neural_layout.addRow("Context memory", QLabel("Not enabled in this foundation checkpoint"))
        layout.addWidget(neural_box)

        experiment_controls = QHBoxLayout()
        run = QPushButton("Run 10-seed experiment")
        run.clicked.connect(self.run_experiment)
        export = QPushButton("Export actual results as JSON + CSV")
        export.clicked.connect(self.export_experiment)
        experiment_controls.addWidget(run)
        experiment_controls.addWidget(export)
        layout.addLayout(experiment_controls)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setMaximumBlockCount(1000)
        layout.addWidget(self.logs)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._drain)
        self._timer.start(50)

    def start(self) -> None:
        self.backend.start(self.scenario.currentText(), self.seed.value())

    def launch_gazebo(self) -> None:
        self.backend.launch_gazebo()

    def reset(self) -> None:
        for label in self.values.values():
            label.setText("unavailable")
        self.backend.reset()

    def stop_processes(self) -> None:
        self.backend.processes.stop_all()

    def run_experiment(self) -> None:
        self.backend.start_experiment(self.scenario.currentText())

    def export_experiment(self) -> None:
        stem, _ = QFileDialog.getSaveFileName(self, "Export actual experiment results", "machinepulse-results.json", "JSON (*.json)")
        if stem:
            self.backend.export_experiment(stem)

    @staticmethod
    def _number(value: object, digits: int = 3) -> str:
        return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "unavailable"

    def _telemetry(self, data: dict) -> None:
        signals = data["signals"]
        for key in ("speed", "current", "voltage", "temperature", "vibration"):
            self.values[key].setText(self._number(signals.get(key)))
        self.values["health"].setText(self._number(data["machine_health"], 1))
        self.values["fault"].setText(data["detected_fault"] or "none / ambiguous")
        self.values["confidence"].setText(self._number(data["diagnostic_confidence"]))
        prediction = data["prediction"]
        self.values["prediction"].setText(f"{prediction['status']}; early warning={prediction['early_warning']}; uncertainty={self._number(prediction['uncertainty'])}")
        self.values["compensation"].setText(f"{data['compensation']['action']} — {data['compensation']['reason']}")
        safety = data["safety"]
        self.values["safety"].setText(f"{safety['decision']}: {safety['output_action']} ({', '.join(safety['reasons'])})")
        neural = data["neural"]
        self.neural.setText(f"active populations={neural.get('active_populations', [])}; spikes={neural.get('spikes', 0)}; status={neural.get('status')}; trusted updates={neural.get('trusted_updates', 0)}")
        self.hypotheses.setText(", ".join(f"{item['name']}={item['score']:.2f}" for item in data["hypotheses"]) or "none")
        for reason in safety["reasons"]:
            if any(word in reason for word in ("stale", "missing", "rejected", "invalid")):
                self.logs.appendPlainText(f"safety: {reason}")

    def _drain(self) -> None:
        while True:
            try:
                kind, value = self._events.get_nowait()
            except queue.Empty:
                return
            if kind == "telemetry":
                self._telemetry(value)
            elif kind == "log":
                self.logs.appendPlainText(str(value))
            elif kind == "state":
                self.state.setText(f"State: {value} • Local backend: ready")
            elif kind == "experiment":
                runs = value["runs"]
                self.logs.appendPlainText(f"experiment: {len(runs)} actual runs completed; ready to export")

    def closeEvent(self, event) -> None:
        self.backend.close()
        event.accept()


def main() -> None:
    import sys

    app = QApplication(sys.argv)
    root = Path(__file__).resolve().parents[2]
    window = MachinePulseWindow(StudioBackend(root))
    try:
        window.show()
        app.exec()
    except Exception as exc:  # noqa: BLE001 - final desktop error boundary
        QMessageBox.critical(window, "MachinePulse Studio", str(exc))
    finally:
        window.backend.close()


if __name__ == "__main__":
    main()
