"""Command-line entry points for fast simulation and measured experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from neurocore import OperatingMode

from .edge import MachinePulseEdge
from .experiments import DEFAULT_SCENARIOS, export_csv, export_json, run_suite
from .platform import (
    CsvMotorAcquisition,
    DataIngestion,
    EquipmentDiagnosticPipeline,
    EquipmentProfile,
    EquipmentRegistry,
    SensorChannel,
)
from .platform.acquisition import SensorHealthMonitor, SensorObservation
from .platform.diagnostics import P8DiagnosticEngine
from .platform.equipment import validate_equipment_type
from .platform.reporting import export_diagnostic_markdown, export_diagnostic_report
from .platform.signal_processing import process_window
from .platform.storage import MachinePulseStore
from .simulation import SCENARIOS, MotorSimulator


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="machinepulse", description="MachinePulse AI 2.0 simulation foundation")
    commands = root.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser("simulate", help="run the fast Python motor simulation")
    simulate.add_argument("--scenario", choices=SCENARIOS, default="normal")
    simulate.add_argument("--seed", type=int, default=1)
    simulate.add_argument("--mode", choices=("observation", "simulation"), default="simulation")
    simulate.add_argument("--output", type=Path, help="optional actual telemetry JSON file")
    experiment = commands.add_parser("experiment", help="run deterministic seeded comparisons")
    experiment.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    experiment.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(DEFAULT_SCENARIOS))
    experiment.add_argument("--output-prefix", type=Path, default=Path("artifacts/foundation"))
    demo = commands.add_parser("platform-demo", help="run a registered-equipment recorded-data foundation demo")
    demo.add_argument("--equipment-id", default="motor-demo-001")
    demo.add_argument("--csv", type=Path)
    demo.add_argument("--registry", type=Path, default=Path("artifacts/equipment-registry.json"))
    demo.add_argument("--seed", type=int, default=7)
    p8 = commands.add_parser("p8-demo", help="run the P8 multi-equipment platform foundation")
    p8.add_argument("--equipment-id", default="motor-p8-001")
    p8.add_argument("--equipment-type", choices=(
        "electric_motor", "bearing", "pump", "fan",
        "gearbox", "compressor", "rotating_machinery",
    ), default="electric_motor")
    p8.add_argument("--output", type=Path, default=Path("artifacts/p8-diagnostic"))
    p8.add_argument("--sqlite", type=Path, default=Path("artifacts/p8-machinepulse.sqlite"))
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "simulate":
        simulator = MotorSimulator(args.scenario, args.seed)
        edge = MachinePulseEdge(seed=args.seed, mode=OperatingMode(args.mode))
        rows = [edge.process(frame.sample) for frame in simulator.frames()]
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"scenario": args.scenario, "seed": args.seed, "samples": len(rows), "final": rows[-1]}, indent=2, allow_nan=False))
        return
    if args.command == "platform-demo":
        sensors = (
            SensorChannel("speed", "rad/s", 100),
            SensorChannel("current", "A", 100),
            SensorChannel("vibration", "g", 100),
            SensorChannel("temperature", "degC", 10),
        )
        equipment = EquipmentProfile(
            equipment_id=args.equipment_id,
            equipment_type="electric_motor",
            sensors=sensors,
            model_versions={"machinepulse": "2.0-foundation", "neurocore": "shadow"},
        )
        registry = EquipmentRegistry(args.registry)
        try:
            registry.register(equipment)
        except ValueError as exc:
            if "already registered" not in str(exc):
                raise
        pipeline = EquipmentDiagnosticPipeline(registry.get(args.equipment_id), seed=args.seed)
        ingestion = DataIngestion()
        if args.csv:
            frames = CsvMotorAcquisition(args.csv).frames()
            samples = [ingestion.motor_sample(frame) for frame in frames]
        else:
            frames = MotorSimulator("sensor_dropout", args.seed).frames()
            samples = [frame.sample for frame in frames]
        telemetry_feedback = [pipeline.process(sample) for sample in samples]
        final_telemetry, final_feedback = telemetry_feedback[-1]
        registry.record_diagnostic(
            args.equipment_id,
            {
                "source": final_telemetry["source"],
                "detected_fault": final_telemetry["detected_fault"],
                "recommendation": final_feedback.recommendation,
                "neural_shadow": final_feedback.neural_shadow,
            },
        )
        print(json.dumps({
            "equipment_id": args.equipment_id,
            "samples": len(samples),
            "source": final_telemetry["source"],
            "detected_fault": final_feedback.detected_fault,
            "recommendation": final_feedback.recommendation,
            "neural_shadow": final_feedback.neural_shadow,
            "registry": str(args.registry),
        }, indent=2, allow_nan=False))
        return
    if args.command == "p8-demo":
        spec = validate_equipment_type(args.equipment_type)
        timestamp_ns = 1_000_000_000
        rng = np.random.default_rng(17)
        vibration = rng.normal(0.05, 0.01, 4096)
        observation = SensorObservation(
            timestamp_ns=timestamp_ns,
            equipment_id=args.equipment_id,
            sensor_id="vibration",
            value=float(np.sqrt(np.mean(vibration**2))),
            unit="g",
            sampling_hz=100.0,
            quality=1.0,
            provenance="deterministic_simulation",
        )
        health = SensorHealthMonitor().assess([observation], stale_seconds=1.0)
        features = process_window(
            vibration,
            sampling_hz=100.0,
            source_signature="deterministic-vibration-window",
        )
        status = P8DiagnosticEngine().classify(
            sensor_health=health,
            rms=features.rms,
            crest=features.crest_factor,
            kurtosis=features.kurtosis,
            trend=features.trend,
        )
        status_dict = {
            "sensor_quality": status.sensor_quality,
            "physical_state": status.physical_state,
            "anomaly": status.anomaly,
            "fault_suspected": status.fault_suspected,
            "fault_classified": status.fault_classified,
            "degradation_trend": status.degradation_trend,
            "failure_predicted": status.failure_predicted,
            "confidence": status.confidence,
            "uncertainty": status.uncertainty,
            "evidence": status.evidence,
            "neural_shadow": status.neural_shadow,
        }
        store = MachinePulseStore(args.sqlite)
        store.register_equipment(
            args.equipment_id,
            args.equipment_type,
            {
                "rated_conditions": spec.rated_conditions,
                "required_channels": spec.required_channels,
                "source": "deterministic_simulation",
            },
        )
        store.record_observation(
            args.equipment_id,
            timestamp_ns,
            "vibration",
            observation.value,
            "g",
            1.0,
            "deterministic_simulation",
        )
        store.record_diagnostic(args.equipment_id, timestamp_ns, status_dict)
        args.output.mkdir(parents=True, exist_ok=True)
        json_path = export_diagnostic_report(
            args.output / "diagnostic.json",
            equipment_id=args.equipment_id,
            timestamp_ns=timestamp_ns,
            status=status_dict,
        )
        markdown_path = export_diagnostic_markdown(
            args.output / "diagnostic.md",
            equipment_id=args.equipment_id,
            timestamp_ns=timestamp_ns,
            status=status_dict,
        )
        store.close()
        print(json.dumps({
            "equipment_id": args.equipment_id,
            "equipment_type": args.equipment_type,
            "source": "deterministic_simulation",
            "sensor_health": health,
            "diagnostic": status_dict,
            "sqlite": str(args.sqlite),
            "json_report": str(json_path),
            "markdown_report": str(markdown_path),
        }, indent=2))
        return
    report = run_suite(tuple(args.seeds), tuple(args.scenarios))
    json_path = export_json(report, args.output_prefix.with_suffix(".json"))
    csv_path = export_csv(report, args.output_prefix.with_suffix(".csv"))
    print(json.dumps({"runs": len(report["runs"]), "aggregate": report["aggregate"], "json": str(json_path), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
