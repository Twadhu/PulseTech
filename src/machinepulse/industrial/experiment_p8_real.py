"""Run P8 recording-aware transfer experiments on cached CWRU/Paderborn data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cwru import load_cwru_windows
from .experiment_p7_real import grouped_sequences
from .p8_real import run_real_dataset
from .paderborn import load_paderborn_windows


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwru-root", required=True)
    parser.add_argument("--paderborn-root", required=True)
    parser.add_argument("--output", default="reports/p8/real.json")
    parser.add_argument("--dataset", choices=["cwru", "paderborn", "both"], default="both")
    args = parser.parse_args()
    report = {
        "schema": "machinepulse.p8-real-validation",
        "version": 1,
        "fault_labels_used_for_normal_training_calibration_or_adaptation": False,
        "passive_data_causal_evidence": False,
        "datasets": {},
    }
    if args.dataset in ("cwru", "both"):
        windows = load_cwru_windows(
            args.cwru_root,
            channel="DE",
            fault_sizes=(7, 14, 21),
            window_samples=4096,
            stride_samples=4096,
        )
        sequences = grouped_sequences(windows, "cwru")
        report["datasets"]["cwru"] = run_real_dataset(sequences, {"1772", "1797"})
    if args.dataset in ("paderborn", "both"):
        windows = load_paderborn_windows(
            args.paderborn_root,
            channel="vibration",
            window_samples=4096,
            stride_samples=4096,
        )
        sequences = grouped_sequences(windows, "paderborn")
        report["datasets"]["paderborn"] = run_real_dataset(
            sequences, {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04"}
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output.resolve()}")
    return report


if __name__ == "__main__":
    main()
