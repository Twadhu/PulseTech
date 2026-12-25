"""Command-line entry point for the frozen P8 synthetic evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .p8_benchmark import run_p8_benchmark


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1,7,42")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--candidates", default="")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--skip-p7", action="store_true")
    parser.add_argument("--output", default="reports/p8/synthetic_development.json")
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    candidates = tuple(value for value in args.candidates.split(",") if value) or None
    report = run_p8_benchmark(
        seeds=seeds,
        length=args.length,
        candidates=candidates,
        expanded=args.expanded,
        include_p7=not args.skip_p7,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"configuration": report["configuration"], "aggregates": report["aggregates"]}, indent=2))
    print(f"Saved {output.resolve()}")
    return report


if __name__ == "__main__":
    main()
