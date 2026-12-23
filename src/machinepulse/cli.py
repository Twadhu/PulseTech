"""Command-line entry points for fast simulation and measured experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurocore import OperatingMode

from .edge import MachinePulseEdge
from .experiments import DEFAULT_SCENARIOS, export_csv, export_json, run_suite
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
    report = run_suite(tuple(args.seeds), tuple(args.scenarios))
    json_path = export_json(report, args.output_prefix.with_suffix(".json"))
    csv_path = export_csv(report, args.output_prefix.with_suffix(".csv"))
    print(json.dumps({"runs": len(report["runs"]), "aggregate": report["aggregate"], "json": str(json_path), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
