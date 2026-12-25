"""Command-line entry points for fast simulation and measured experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from neurocore import OperatingMode

from .digital_twin import DCMotorFault, DCMotorParameters, DCMotorState, DCMotorTwin
from .edge import MachinePulseEdge
from .experiments import DEFAULT_SCENARIOS, export_csv, export_json, run_suite
from .fault_hypothesis import rank_hypotheses
from .intervention_lab import virtual_intervention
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
from .workbench import (
    ExperimentConfig,
    ExperimentStore,
    P9Simulation,
    reproducible_baseline,
)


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
    p9 = commands.add_parser("p9-demo", help="run the P9 industrial workbench deterministic experiment")
    p9.add_argument("--equipment-id", default="motor-p9-001")
    p9.add_argument("--scenario", choices=("healthy", "variable_load", "sensor_dropout", "gradual_degradation", "sudden_fault"), default="healthy")
    p9.add_argument("--seed", type=int, default=17)
    p9.add_argument("--steps", type=int, default=300)
    p9.add_argument("--sqlite", type=Path, default=Path("artifacts/p9-workbench.sqlite"))
    p9.add_argument("--output", type=Path, default=Path("artifacts/p9-workbench"))
    p10 = commands.add_parser("p10-demo", help="run the P10 DC motor digital-twin demonstration")
    p10.add_argument("--steps", type=int, default=3000)
    p10.add_argument("--dt", type=float, default=0.001)
    p10.add_argument("--voltage", type=float, default=12.0)
    p10.add_argument("--load", type=float, default=0.05)
    p10.add_argument("--output", type=Path, default=Path("artifacts/p10-digital-twin"))
    p11 = commands.add_parser("p11-demo", help="run the P11 physical intelligence lab")
    p11.add_argument("--equipment-id", default="motor-p11-001")
    p11.add_argument("--seed", type=int, default=17)
    p11.add_argument("--steps", type=int, default=1000)
    p11.add_argument("--output", type=Path, default=Path("artifacts/p11-physical-lab"))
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
    if args.command == "p11-demo":
        parameters = DCMotorParameters(2.0, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, 100.0)
        twin = DCMotorTwin(parameters)
        state = DCMotorState(0.0, 0.0, 0.0, 25.0)
        fault = DCMotorFault(friction_scale=1.5, load_torque_nm=0.05)
        observations = []
        for timestep in range(args.steps):
            state = twin.step_rk4(
                state,
                dt_s=0.001,
                voltage_v=12.0,
                fault=fault,
            )
            observations.append((state.current_a, state.angular_velocity_rad_s, state.temperature_c))
        _, hypothesis_status = rank_hypotheses(
            speed_residual=-1.0,
            current_residual=0.5,
            temperature_residual=2.0,
            sensor_health={"speed": 1.0, "current": 1.0, "temperature": 1.0},
        )
        intervention = virtual_intervention(
            parameters,
            DCMotorState(0.0, 0.0, 0.0, 25.0),
            steps=100,
            dt_s=0.001,
            voltage_v=10.0,
            load_torque_nm=0.02,
            cooling_scale=0.8,
        )
        report = {
            "equipment_id": args.equipment_id,
            "seed": args.seed,
            "source": "deterministic_simulation",
            "final_state": {
                "current_a": state.current_a,
                "angular_velocity_rad_s": state.angular_velocity_rad_s,
                "temperature_c": state.temperature_c,
            },
            "hypothesis_status": hypothesis_status,
            "intervention": {
                "parameters": intervention.intervention,
                "constraints": intervention.constraints,
                "final_with_intervention": intervention.final_with_intervention.__dict__,
                "final_no_intervention": intervention.final_no_intervention.__dict__,
            },
            "limitations": [
                "deterministic twin",
                "no physical machine validation",
                "no real intervention",
                "hypotheses are not calibrated probabilities",
            ],
        }
        args.output.mkdir(parents=True, exist_ok=True)
        json_path = args.output / "p11-physical-lab.json"
        markdown_path = args.output / "p11-physical-lab.md"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        markdown_path.write_text(
            "# P11 physical intelligence lab\n\n"
            f"- Equipment: `{args.equipment_id}`\n"
            f"- Seed: `{args.seed}`\n"
            f"- Final speed: `{state.angular_velocity_rad_s:.6f} rad/s`\n"
            f"- Final current: `{state.current_a:.6f} A`\n"
            f"- Final temperature: `{state.temperature_c:.6f} C`\n"
            f"- Hypothesis status: `{hypothesis_status}`\n"
            "- Source: deterministic simulation\n",
            encoding="utf-8",
        )
        print(json.dumps({"json_report": str(json_path), "markdown_report": str(markdown_path), "final_state": report["final_state"]}, indent=2))
        return
    if args.command == "p10-demo":
        parameters = DCMotorParameters(
            resistance_ohm=2.0,
            inductance_h=0.01,
            back_emf_constant_v_s_rad=0.1,
            torque_constant_nm_a=0.1,
            inertia_kg_m2=0.01,
            friction_nm_s_rad=0.02,
            thermal_resistance_c_per_w=2.0,
            thermal_capacitance_j_per_c=100.0,
        )
        twin = DCMotorTwin(parameters)
        state = DCMotorState(0.0, 0.0, 0.0, 25.0)
        fault = DCMotorFault(load_torque_nm=args.load)
        rows = []
        for timestep in range(args.steps):
            state = twin.step_rk4(
                state,
                dt_s=args.dt,
                voltage_v=args.voltage,
                fault=fault,
            )
            rows.append({
                "timestep": timestep,
                "time_s": timestep * args.dt,
                "current_a": state.current_a,
                "angular_velocity_rad_s": state.angular_velocity_rad_s,
                "angle_rad": state.angle_rad,
                "temperature_c": state.temperature_c,
                "source": "deterministic_digital_twin",
            })
        args.output.mkdir(parents=True, exist_ok=True)
        report = {
            "source": "deterministic_digital_twin",
            "steps": args.steps,
            "dt_s": args.dt,
            "voltage_v": args.voltage,
            "load_torque_nm": args.load,
            "final": rows[-1],
            "model": "DC motor RK4 electrical/mechanical/thermal",
            "hardware_claim": "none",
            "safety": "no actuation authority",
        }
        json_path = args.output / "p10-digital-twin.json"
        markdown_path = args.output / "p10-digital-twin.md"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        markdown_path.write_text(
            "# P10 DC motor digital-twin demo\n\n"
            f"- Source: deterministic digital twin\n"
            f"- Steps: {args.steps}\n"
            f"- dt: {args.dt} s\n"
            f"- Final speed: {state.angular_velocity_rad_s:.6f} rad/s\n"
            f"- Final current: {state.current_a:.6f} A\n"
            f"- Final temperature: {state.temperature_c:.6f} C\n"
            "- Hardware claim: none\n"
            "- Actuation authority: none\n",
            encoding="utf-8",
        )
        print(json.dumps({"report": str(json_path), "final": rows[-1]}, indent=2))
        return
    if args.command == "p9-demo":
        simulator = P9Simulation(seed=args.seed, equipment_id=args.equipment_id)
        frames = simulator.replay(
            scenario=args.scenario,
            steps=args.steps,
        )
        config = ExperimentConfig(
            experiment_id=f"p9-{args.scenario}-{args.seed}",
            dataset_id=f"simulation:{args.scenario}",
            equipment_id=args.equipment_id,
            seed=args.seed,
            model_name="moving_average_persistence",
            model_version="1.0",
            hyperparameters={"window": 5},
            feature_config={"vibration": "raw"},
            split_manifest={"train": "first_half", "test": "second_half", "overlap": False},
        )
        store = ExperimentStore(args.sqlite)
        store.create(config)
        result = reproducible_baseline(frames, seed=args.seed)
        store.complete(config.experiment_id, result)
        store.close()
        args.output.mkdir(parents=True, exist_ok=True)
        report = {
            "experiment": config.experiment_id,
            "scenario": args.scenario,
            "seed": args.seed,
            "source": "deterministic_simulation",
            "equipment_id": args.equipment_id,
            "frame_count": len(frames),
            "ground_truth_counts": {
                truth: sum(frame.ground_truth == truth for frame in frames)
                for truth in sorted({frame.ground_truth for frame in frames})
            },
            "baseline": result,
            "sqlite": str(args.sqlite),
            "limitations": [
                "Synthetic labels and signals only.",
                "No real equipment field validation.",
                "No remaining-useful-life claim.",
            ],
        }
        json_path = args.output / "p9-experiment.json"
        markdown_path = args.output / "p9-experiment.md"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        markdown_path.write_text(
            "# P9 reproducible simulation experiment\n\n"
            f"- Experiment: `{config.experiment_id}`\n"
            f"- Scenario: `{args.scenario}`\n"
            f"- Seed: `{args.seed}`\n"
            f"- Frames: `{len(frames)}`\n"
            f"- Source: deterministic simulation\n"
            f"- Ground truth counts: `{report['ground_truth_counts']}`\n"
            f"- Persistence MAE: `{result['persistence_mae']:.6f}`\n"
            f"- Moving-average MAE: `{result['moving_average_mae']:.6f}`\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "experiment": config.experiment_id,
            "scenario": args.scenario,
            "frames": len(frames),
            "baseline": result,
            "json_report": str(json_path),
            "markdown_report": str(markdown_path),
            "sqlite": str(args.sqlite),
        }, indent=2))
        return
    report = run_suite(tuple(args.seeds), tuple(args.scenarios))
    json_path = export_json(report, args.output_prefix.with_suffix(".json"))
    csv_path = export_csv(report, args.output_prefix.with_suffix(".csv"))
    print(json.dumps({"runs": len(report["runs"]), "aggregate": report["aggregate"], "json": str(json_path), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
