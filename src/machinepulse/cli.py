"""Command-line entry points for fast simulation and measured experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    report = run_suite(tuple(args.seeds), tuple(args.scenarios))
    json_path = export_json(report, args.output_prefix.with_suffix(".json"))
    csv_path = export_csv(report, args.output_prefix.with_suffix(".csv"))
    print(json.dumps({"runs": len(report["runs"]), "aggregate": report["aggregate"], "json": str(json_path), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
