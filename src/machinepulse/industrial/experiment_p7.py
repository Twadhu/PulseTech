"""CLI for the complete deterministic P7 synthetic benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .p7_benchmark import run_benchmark


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 7, 42])
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--output", default="reports/p7/synthetic.json")
    args = parser.parse_args()
    report = run_benchmark(
        seeds=tuple(args.seeds),
        length=args.length,
        ablations=not args.no_ablations,
        only=None if args.only is None else tuple(args.only),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for result in report["results"]:
        unseen = result["splits"]["unseen"]
        print(
            f"{result['model']} seed={result['seed']} "
            f"unseen_rmse={unseen['rmse']:.6f} "
            f"updates={unseen['update_frequency']:.3f} "
            f"multi_step_h8={result['multi_step_rmse_by_horizon'][-1]:.6f}"
        )
    print(f"Saved {output.resolve()}")
    return report


if __name__ == "__main__":
    main()
