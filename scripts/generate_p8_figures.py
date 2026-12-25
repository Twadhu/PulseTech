"""Generate P8 architecture and verified-result figures from saved JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "p8"
OUTPUT = REPORTS / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.dpi": 140,
    "savefig.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NAMES = {
    "p8_global_rms": "Global RMS",
    "p8_global_robust": "Global MAD",
    "p8_entity_robust": "Entity MAD",
    "p8_unsigned_sequential": "Unsigned seq.",
    "p8_signed_cusum": "Signed CUSUM",
    "p8_aux_conservative": "Conservative",
    "p8_aux_sensitive": "Sensitive",
    "p8_aux_conformal": "Conformal",
    "p8_aux_tradeoff": "50% tradeoff",
}
COLORS = {
    "p8_global_rms": "#8395A7",
    "p8_global_robust": "#6C7A89",
    "p8_entity_robust": "#596275",
    "p8_unsigned_sequential": "#D9903D",
    "p8_signed_cusum": "#C26D4B",
    "p8_aux_conservative": "#167D8D",
    "p8_aux_sensitive": "#5B6ABF",
    "p8_aux_conformal": "#3C9A78",
    "p8_aux_tradeoff": "#A8557A",
}


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUTPUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, text, color, fontsize=9):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.2,
        edgecolor=color,
        facecolor=color + "18",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)
    return patch


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={
        "arrowstyle": "->", "lw": 1.25, "color": "#45535F", "shrinkA": 2, "shrinkB": 2,
    })


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(15, 8.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("NeuroCore P8 chronological computational graph", loc="left", fontsize=18, fontweight="bold", pad=18)
    ax.text(0, 0.965, "Physical prediction and auxiliary deviation monitoring remain separate; diagnostics precede learning.", fontsize=11, color="#52616B")

    box(ax, 0.02, 0.72, 0.15, 0.14, "Timestamped input\nobservation · health\ndelayed actions", "#386087")
    box(ax, 0.22, 0.72, 0.15, 0.14, "Health-filled state\nfast · medium · slow\n3 action taps", "#386087")
    box(ax, 0.42, 0.72, 0.15, 0.14, "15 features\nbias · states · tanh\naction history", "#386087")
    box(ax, 0.62, 0.72, 0.16, 0.14, "P7 physical readout\nshared + adapter\n30 MACs", "#167D8D")
    box(ax, 0.83, 0.72, 0.15, 0.14, "Physical prediction\nresidual · variance\nP7 surprise", "#167D8D")
    for x1, x2 in ((0.17, 0.22), (0.37, 0.42), (0.57, 0.62), (0.78, 0.83)):
        arrow(ax, x1, 0.79, x2, 0.79)

    box(ax, 0.22, 0.43, 0.15, 0.14, "Monitor persistence\nprevious healthy /\nhealth-filled sample", "#6B5B95")
    box(ax, 0.42, 0.43, 0.15, 0.14, "Auxiliary prediction\n25% P7 + 75% persistence\n4 MACs", "#6B5B95")
    box(ax, 0.62, 0.43, 0.16, 0.14, "Normal-only calibration\nRMS/MAD scale · quantile\ndropout growth", "#6B5B95")
    box(ax, 0.83, 0.43, 0.15, 0.14, "Evidence + intervals\nalarm · abstain · fallback\nadvisory only", "#6B5B95")
    arrow(ax, 0.295, 0.72, 0.295, 0.57)
    arrow(ax, 0.90, 0.72, 0.57, 0.50)
    arrow(ax, 0.37, 0.50, 0.42, 0.50)
    arrow(ax, 0.57, 0.50, 0.62, 0.50)
    arrow(ax, 0.78, 0.50, 0.83, 0.50)

    box(ax, 0.08, 0.14, 0.21, 0.15, "Learning authorization\nexternal normal request\ninitialized · healthy · no alarm", "#B05C45")
    box(ax, 0.40, 0.14, 0.21, 0.15, "Authorized P7 adaptation\nvariance EWMA · event-gated NLMS\nadapter leakage + norm clamp", "#B05C45")
    box(ax, 0.71, 0.14, 0.21, 0.15, "Post-decision state update\ntemporal state · persistence\nappend current action", "#386087")
    arrow(ax, 0.90, 0.43, 0.29, 0.23)
    arrow(ax, 0.29, 0.215, 0.40, 0.215)
    arrow(ax, 0.61, 0.215, 0.71, 0.215)
    arrow(ax, 0.71, 0.16, 0.15, 0.72)

    ax.text(0.02, 0.055, "Checkpoint: physical + monitor + session state", fontsize=10, color="#45535F")
    ax.text(0.40, 0.055, "Reference: 7,344 array bytes · 34 prediction MACs · 30 triggered-update MACs", fontsize=10, color="#45535F")
    ax.text(0.02, 0.018, "Host software evidence only — MCU/FPGA timing, energy, and physical safety are not measured.", fontsize=10, color="#A13D3D", fontweight="bold")
    save(fig, "p8_architecture.png")


def final_acceptance(final: dict) -> None:
    aggregates = final["aggregates"]
    names = list(aggregates)
    labels = [NAMES[name] for name in names]
    colors = [COLORS[name] for name in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    panels = [
        (("false_alarm_rate", "missed_deviation_rate"), (0.05, 0.40), "Detection operating point", "Rate"),
        (("calibration_coverage_error",), (0.10,), "Auxiliary interval calibration error", "Absolute error from 95% coverage"),
        (("h8_rmse", "unseen_rmse"), (0.11714182897, 0.0615401838), "Physical prediction constraints", "RMSE"),
        (("update_frequency",), (0.40,), "Authorized adaptation", "Update frequency"),
    ]
    for ax, (metrics, targets, title, ylabel) in zip(axes.flat, panels):
        width = 0.36 if len(metrics) == 2 else 0.58
        for j, metric in enumerate(metrics):
            offset = (j - (len(metrics) - 1) / 2) * width
            values = [aggregates[name][metric] for name in names]
            bars = ax.bar(x + offset, values, width, label=metric.replace("_", " "), color=colors, alpha=0.78 if j else 1.0)
            if len(metrics) == 1:
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
            ax.axhline(targets[j], color="#B83333" if j == 0 else "#D17A22", linestyle="--", linewidth=1.3, label=f"target {targets[j]:.4g}")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels, rotation=28, ha="right")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Final held-out P8 evaluation — five seeds, length 512\nEvery candidate fails at least one frozen primary criterion; decision: REDESIGN", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "p8_final_acceptance.png")


def conservative_seeds(final: dict) -> None:
    rows = [row for row in final["results"] if row["model"] == "p8_aux_conservative"]
    seeds = [str(row["seed"]) for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for metric, offset, label, color in (
        ("false_alarm_rate", -0.18, "False alarm", "#167D8D"),
        ("missed_deviation_rate", 0.18, "Missed deviation", "#B05C45"),
    ):
        values = [row["summary"][metric] for row in rows]
        axes[0].bar(x + offset, values, 0.36, label=label, color=color)
        for i, value in enumerate(values):
            axes[0].text(i + offset, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    axes[0].axhline(0.05, color="#167D8D", linestyle="--", linewidth=1)
    axes[0].axhline(0.40, color="#B05C45", linestyle="--", linewidth=1)
    axes[0].set_title("Conservative monitor: detection by held-out seed", fontweight="bold")
    axes[0].set_ylabel("Rate")
    axes[0].legend()

    width = 0.25
    for j, (metric, label, color, target) in enumerate((
        ("h8_rmse", "H8", "#386087", 0.11714182897),
        ("unseen_rmse", "Unseen", "#5B6ABF", 0.0615401838),
        ("retention_rmse", "Retention", "#3C9A78", 0.0390750465),
    )):
        values = [row["summary"][metric] for row in rows]
        axes[1].bar(x + (j - 1) * width, values, width, label=label, color=color)
        axes[1].axhline(target, color=color, linestyle="--", linewidth=1)
    axes[1].set_title("Physical prediction by held-out seed", fontweight="bold")
    axes[1].set_ylabel("RMSE")
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(x, seeds)
        ax.set_xlabel("Final seed")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Six of seven targets pass; missed deviations remain the decisive failure", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save(fig, "p8_conservative_seeds.png")


def expanded_conservative(final: dict) -> None:
    rows = [row for row in final["results"] if row["model"] == "p8_aux_conservative"]
    scenarios = list(rows[0]["expanded"])
    x = np.arange(len(scenarios))
    fa = [np.mean([row["expanded"][s]["false_alarm_rate"] for row in rows]) if rows[0]["expanded"][s]["false_alarm_rate"] is not None else np.nan for s in scenarios]
    missed = [np.mean([row["expanded"][s]["missed_deviation_rate"] for row in rows]) if rows[0]["expanded"][s]["missed_deviation_rate"] is not None else np.nan for s in scenarios]
    coverage = [np.mean([row["expanded"][s]["calibration_coverage_error"] for row in rows]) for s in scenarios]
    fig, ax = plt.subplots(figsize=(14, 6))
    width = 0.26
    ax.bar(x - width, fa, width, label="False-alarm rate", color="#167D8D")
    ax.bar(x, missed, width, label="Missed-deviation rate", color="#B05C45")
    ax.bar(x + width, coverage, width, label="Coverage error", color="#6B5B95")
    ax.axhline(0.05, color="#167D8D", linestyle="--", linewidth=1)
    ax.axhline(0.40, color="#B05C45", linestyle="--", linewidth=1)
    ax.axhline(0.10, color="#6B5B95", linestyle="--", linewidth=1)
    ax.set_xticks(x, [s.replace("_", "\n") for s in scenarios])
    ax.set_ylabel("Mean over five final seeds")
    ax.set_title("Expanded stress scenarios — conservative monitor\nMissing bars indicate that the scenario has no samples of that class", fontsize=15, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    save(fig, "p8_expanded_conservative.png")


def real_transfer(real: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, dataset, title in zip(axes, ("cwru", "paderborn"), ("CWRU", "Paderborn")):
        data = real["datasets"][dataset]
        p7 = data["p7_controls"]
        p8 = data["p8"]["candidates"]
        entries = [
            ("P7 direct", p7["p7_direct_shared_transfer"]),
            ("Persistence", p7["persistence"]),
            ("Context only", p8["context_calibration_only"]),
            ("Conservative", p8["aux_conservative_context"]),
            ("Sensitive", p8["aux_sensitive_context"]),
            ("Selective adapt", p8["selective_weight_adaptation"]),
        ]
        labels = [entry[0] for entry in entries]
        x = np.arange(len(entries))
        width = 0.26
        balanced = [entry[1]["balanced_accuracy"] for entry in entries]
        fa = [entry[1]["false_alarm_rate"] for entry in entries]
        missed = [entry[1]["missed_fault_rate"] for entry in entries]
        ax.bar(x - width, balanced, width, label="Balanced accuracy", color="#386087")
        ax.bar(x, fa, width, label="False alarm", color="#167D8D")
        ax.bar(x + width, missed, width, label="Missed fault", color="#B05C45")
        ax.axhline(0.05, color="#167D8D", linestyle="--", linewidth=1)
        ax.axhline(0.40, color="#B05C45", linestyle="--", linewidth=1)
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Rate")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Cached real-data transfer — recording-disjoint, not independent-bearing validation\nPassive recordings provide no causal action-effect evidence", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save(fig, "p8_real_transfer.png")


def numerics(numeric: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    labels = ["Float32\nvs float64", "Q16 short\n256", "Q16 full\n2,000", "Host C float64\nvs Python", "Host C Q16\nvs Python"]
    values = [
        numeric["python"]["float32_max_abs_prediction_error"],
        numeric["python"]["q16_short_256_max_abs_prediction_error"],
        numeric["python"]["q16_max_abs_prediction_error"],
        numeric["host_c"]["float64_max_abs_prediction_error_vs_scalar_python"],
        numeric["host_c"]["q16_max_abs_prediction_error_vs_python_q16"],
    ]
    plot_values = [max(value, 1e-16) for value in values]
    bars = axes[0].bar(labels, plot_values, color=["#5B6ABF", "#167D8D", "#167D8D", "#386087", "#386087"])
    axes[0].set_yscale("log")
    axes[0].axhline(5e-3, color="#B83333", linestyle="--", label="Q16 limit 0.005")
    axes[0].axhline(1e-12, color="#D17A22", linestyle="--", label="float64 limit 1e-12")
    for bar, value in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, max(value, 1e-16), "0 (floor shown)" if value == 0 else f"{value:.3g}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(1e-17, 1e-1)
    axes[0].set_ylabel("Maximum absolute error (log scale)")
    axes[0].set_title("Trained conservative deterministic probe", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.2)

    sizes = [numeric["host_c"]["summary"]["double_state_bytes"], numeric["host_c"]["summary"]["q16_state_bytes"]]
    bars = axes[1].bar(["Float64 C state", "Q16.16 C state"], sizes, color=["#386087", "#167D8D"], width=0.55)
    for bar, value in zip(bars, sizes):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value, f"{value} B", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylim(0, 780)
    axes[1].set_ylabel("Host sizeof(state), bytes")
    axes[1].set_title("Single fixed-configuration host state", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("Numerical equivalence is verified only on declared probes\nSeparate random-model Q16 stress fails after event-gate divergence (max error ≈ 0.066676)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "p8_numerics.png")


def main() -> None:
    final = load("synthetic_final.json")
    architecture()
    final_acceptance(final)
    conservative_seeds(final)
    expanded_conservative(final)
    real_transfer(load("real.json"))
    numerics(load("numerics.json"))
    print(json.dumps({"generated": sorted(path.name for path in OUTPUT.glob("*.png"))}, indent=2))


if __name__ == "__main__":
    main()
