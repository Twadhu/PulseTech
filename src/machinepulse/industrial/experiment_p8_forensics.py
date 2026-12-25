"""CLI for immutable-P7 calibration forensic experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .p8_forensics import run_forensics


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 7, 42])
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--output", default="reports/p8/calibration_forensics.json")
    args = parser.parse_args()
    report = run_forensics(tuple(args.seeds), length=args.length)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for result in report["results"]:
        print(f"seed={result['seed']}")
        for method, metrics in result["detection"].items():
            print(
                f"  {method:26s} FA={metrics['novel_false_alarm_rate']:.4f} "
                f"miss={metrics['missed_deviation_rate']:.4f} "
                f"coverage_error={metrics.get('novel_calibration_coverage_error', 'n/a')}"
            )
    print(f"Saved {output.resolve()}")
    return report


if __name__ == "__main__":
    main()
