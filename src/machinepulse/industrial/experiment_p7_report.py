"""Aggregate actual P7 JSON results and generate reproducible figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def aggregate(synthetic: dict) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for result in synthetic["results"]:
        grouped.setdefault(result["model"], []).append(result)
    rows = []
    for name, results in grouped.items():
        row = {"model": name, "seeds": len(results)}
        metrics = {
            "unseen_rmse": [item["splits"]["unseen"]["rmse"] for item in results],
            "novel_rmse": [item["splits"]["novel"]["rmse"] for item in results],
            "retention_rmse": [item["splits"]["retention"]["rmse"] for item in results],
            "multi_step_h1": [item["multi_step_rmse_by_horizon"][0] for item in results],
            "multi_step_h4": [item["multi_step_rmse_by_horizon"][3] for item in results],
            "multi_step_h8": [item["multi_step_rmse_by_horizon"][7] for item in results],
            "update_frequency": [item["splits"]["unseen"]["update_frequency"] for item in results],
            "false_alarm_rate": [item["splits"]["novel"]["false_alarm_rate"] for item in results],
            "missed_deviation_rate": [item["splits"]["deviation"]["missed_deviation_rate"] for item in results],
            "calibration_coverage_error": [item["splits"]["novel"]["calibration_coverage_error"] for item in results],
            "retention_rmse_ratio": [item["retention_rmse_ratio"] for item in results],
            "latency_us": [item["splits"]["unseen"]["latency_microseconds_per_observation"] for item in results],
        }
        for metric, values in metrics.items():
            valid = [float(value) for value in values if value is not None and np.isfinite(value)]
            row[metric + "_mean"] = float(np.mean(valid)) if valid else None
            row[metric + "_std"] = float(np.std(valid)) if valid else None
        adaptation = [
            item["adaptation_samples"]["median"]
            for item in results
            if item["adaptation_samples"]["median"] is not None
        ]
        row["adaptation_samples_median"] = float(np.median(adaptation)) if adaptation else None
        row["persistent_state_bytes"] = results[-1]["resources"]["persistent_state_bytes"]
        row["transient_state_bytes"] = results[-1]["resources"]["transient_state_bytes"]
        row["prediction_multiply_adds"] = results[-1]["resources"].get("prediction_multiply_adds")
        row["update_multiply_adds"] = results[-1]["resources"].get(
            "update_multiply_adds_when_triggered",
            results[-1]["resources"].get("update_multiply_adds"),
        )
        rows.append(row)
    return rows


def save_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(rows: list[dict], path: Path) -> None:
    names = [row["model"] for row in rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for axis, metric, title, log in (
        (axes[0, 0], "unseen_rmse", "Unseen-condition one-step RMSE", False),
        (axes[0, 1], "multi_step_h8", "Eight-step open-loop RMSE", True),
        (axes[1, 0], "update_frequency", "Learning update frequency", False),
    ):
        means = np.asarray([row[metric + "_mean"] for row in rows])
        stds = np.asarray([row[metric + "_std"] for row in rows])
        axis.bar(x, means, yerr=stds, capsize=3, color="#3568a8")
        axis.set_title(title)
        axis.set_xticks(x, names, rotation=55, ha="right")
        if log:
            axis.set_yscale("log")
        axis.grid(axis="y", alpha=0.25)
    width = 0.36
    axes[1, 1].bar(
        x - width / 2,
        [row["false_alarm_rate_mean"] for row in rows],
        width,
        label="False alarms (novel)",
    )
    axes[1, 1].bar(
        x + width / 2,
        [row["missed_deviation_rate_mean"] for row in rows],
        width,
        label="Missed deviations",
    )
    axes[1, 1].set_title("Detection errors")
    axes[1, 1].set_xticks(x, names, rotation=55, ha="right")
    axes[1, 1].legend()
    axes[1, 1].grid(axis="y", alpha=0.25)
    fig.suptitle("P7 synthetic benchmark: mean and sample-standard-deviation across seeds 1, 7, 42")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_ablations(rows: list[dict], path: Path) -> None:
    selected = [row for row in rows if row["model"].startswith("p7")]
    names = [row["model"] for row in selected]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    width = 0.26
    for offset, metric, label in (
        (-width, "unseen_rmse", "Unseen"),
        (0.0, "novel_rmse", "Novel"),
        (width, "retention_rmse", "Retention"),
    ):
        axes[0].bar(x + offset, [row[metric + "_mean"] for row in selected], width, label=label)
    axes[0].set_title("One-step error")
    axes[0].legend()
    for horizon, label in (("multi_step_h1", "H1"), ("multi_step_h4", "H4"), ("multi_step_h8", "H8")):
        axes[1].plot(x, [row[horizon + "_mean"] for row in selected], marker="o", label=label)
    axes[1].set_title("Open-loop error")
    axes[1].legend()
    axes[2].bar(x, [row["update_frequency_mean"] for row in selected], color="#6a4c93")
    axes[2].set_title("Update frequency")
    for axis in axes:
        axis.set_xticks(x, names, rotation=55, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_real(real_reports: dict[str, dict], path: Path) -> None:
    datasets = list(real_reports)
    direct = [real_reports[name]["p7_direct_shared_transfer"] for name in datasets]
    adapted = [real_reports[name]["p7_normal_only_adaptation"] for name in datasets]
    persistence = [real_reports[name]["persistence"] for name in datasets]
    x = np.arange(len(datasets))
    width = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for offset, values, label in (
        (-width, direct, "P7 direct"),
        (0.0, adapted, "P7 normal adaptation"),
        (width, persistence, "Persistence"),
    ):
        axes[0].bar(x + offset, [value["balanced_accuracy"] for value in values], width, label=label)
        axes[1].bar(x + offset, [value["normal_rmse"] for value in values], width, label=label)
    axes[0].set_title("Normal/fault balanced accuracy")
    axes[1].set_title("Normal prediction RMSE (normalized features)")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.set_xticks(x, datasets)
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", default="reports/p7/synthetic.json")
    parser.add_argument("--real-cwru", default="reports/p7/real-cwru.json")
    parser.add_argument("--real-paderborn", default="reports/p7/real-paderborn.json")
    parser.add_argument("--output-dir", default="reports/p7")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    synthetic = json.loads(Path(args.synthetic).read_text(encoding="utf-8"))
    rows = aggregate(synthetic)
    save_csv(rows, output / "synthetic_comparison.csv")
    plot_comparison(rows, output / "synthetic_comparison.png")
    plot_ablations(rows, output / "ablations.png")
    real = {}
    for name, filename in (("cwru", args.real_cwru), ("paderborn", args.real_paderborn)):
        path = Path(filename)
        if path.exists():
            real[name] = json.loads(path.read_text(encoding="utf-8"))["datasets"][name]
    if real:
        plot_real(real, output / "real_validation.png")
    summary = {
        "schema": "machinepulse.p7-aggregate-results",
        "version": 1,
        "synthetic": rows,
        "real": real,
        "energy": "not_measured",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))
    return summary


if __name__ == "__main__":
    main()
