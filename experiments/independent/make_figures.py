"""Report figures from the machine-readable results. No numbers are typed in here."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("reports/independent")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else R / "figures")
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})


def load(name):
    return json.loads((R / name).read_text())


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. Information retained by each formulation.
rows = [r for r in load("oscillator_information.json")["information"] if r["entity"] == "entity-a"]
fig, ax = plt.subplots(figsize=(6.6, 3.1))
n = [r["samples_after_onset"] for r in rows]
for key, color, label in (("trajectory_known_nuisance", BLUE, "Trajectory, nuisances known"),
                          ("trajectory_unknown_nuisance_observation_only", AQUA, "Trajectory, 8 nuisances unknown"),
                          ("one_step_known_nuisance", ORANGE, "One-step residual (P8.2-D / P8.3)")):
    ax.plot(n, [r[key] for r in rows], color=color, lw=2, marker="o", ms=6, label=label)
ax.set_yscale("log")
ax.set(xlabel="Samples after fault onset", ylabel="Fisher information (log scale)",
       title="Fault information about spring stiffness, entity A")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
save(fig, "information.png")

# 2. Oscillator hold-out: false alarms against misses, per seed.
data = load("oscillator_holdout.json")["protocols"]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
names = [("neurocore", GRAY, "s", "NeuroCore"), ("P8_3_profile", ORANGE, "^", "P8.3 profile"),
         ("anchored", BLUE, "o", "Anchored")]
for ax, protocol, title in zip(axes, ("published", "corrected"), ("As published", "Load bug corrected")):
    for name, color, marker, label in names:
        x = [r["metrics"][name]["novel"]["false_alarm"] for r in data[protocol]["results"]]
        y = [r["metrics"][name]["deviation"]["missed"] for r in data[protocol]["results"]]
        ax.scatter(x, y, s=42, color=color, marker=marker, edgecolor="white", linewidth=1, label=label, zorder=3)
    ax.axvline(0.05, color=MUTED, lw=1, ls="--")
    ax.axhline(0.40, color=MUTED, lw=1, ls="--")
    ax.set(title=title, xlabel="False alarms, novel healthy", xlim=(-0.01, 0.22), ylim=(0, 1))
axes[0].set_ylabel("Missed fault samples")
axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
save(fig, "oscillator_holdout.png")

# 3. Three-hour healthy run.
data = load("motor_long_normal.json")["mean"]
cases = [("healthy_nominal", "Nominal"), ("healthy_novel_load", "Novel load"),
         ("healthy_tolerated_wear", "Tolerated wear")]
methods = [("anchored_+Th+test", "Anchored"), ("residual_ewma", "Residual EWMA"),
           ("residual_cusum", "Residual CUSUM"), ("rls", "RLS parameters")]
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3), sharey=True)
for ax, (case, title) in zip(axes, cases):
    v = [100 * data[m][case]["false_alarm"] for m, _ in methods]
    ax.barh(range(4), v, height=0.55, color=[BLUE, GRAY, GRAY, GRAY])
    for k, value in enumerate(v):
        ax.text(value + 1, k, f"{value:.1f}%", va="center", color=INK, fontsize=8)
    ax.set(title=title, xlim=(0, 70), yticks=range(4), yticklabels=[q for _, q in methods])
    ax.grid(axis="y", visible=False)
axes[0].invert_yaxis()
axes[1].set_xlabel("Healthy time in alarm (%)")
save(fig, "long_normal.png")

# 4. Isolation verdict by scenario with and without the torque sensor.
data = load("motor_holdout.json")["aggregate"]
faults = [s for s in data["anchored_+Th+test"] if isinstance(data["anchored_+Th+test"][s], dict)
          and "final_verdicts" in data["anchored_+Th+test"][s] and not s.startswith("healthy")]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.0), sharey=True)
for ax, name, title in zip(axes, ("anchored_+Th+test", "anchored_+Th+test+torque"),
                           ("V, i, speed, temperature, idle test", "... plus torque sensor")):
    left = np.zeros(len(faults))
    verdicts = [data[name][s]["final_verdicts"] for s in faults]
    for key, color, label in (("exact", BLUE, "Named exactly"), ("in_ambiguity_set", AQUA, "In ambiguity set"),
                              ("wrong", ORANGE, "Wrong"), ("undetected", GRAY, "Undetected")):
        v = np.array([sum(c for k, c in d.items() if k.startswith(key)) for d in verdicts], float)
        v *= 100 / np.array([sum(d.values()) for d in verdicts])
        ax.barh(range(len(faults)), v, left=left, height=0.62, color=color, edgecolor="white", lw=1, label=label)
        left += v
    ax.set(title=title, xlabel="Episodes (%)", yticks=range(len(faults)),
           yticklabels=[s.replace("_", " ") for s in faults], xlim=(0, 100))
    ax.title.set_fontsize(8.5)
    ax.grid(axis="y", visible=False)
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center",
           bbox_to_anchor=(0.5, -0.12))
save(fig, "isolation.png")

# 5. Fault-size limits.
data = load("motor_sizes.json")["mean"]["Th+test"]
panels = [("resistance", "Resistance rise (%)", 100), ("friction", "Friction rise (%)", 100),
          ("cooling", "Thermal resistance rise (%)", 100), ("current_sensor", "Current offset (A)", 1),
          ("magnet", "Magnet loss (%)", -100), ("temperature_sensor", "Temperature offset (K)", 1)]
fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.9), sharey=True)
for ax, (fault, label, factor) in zip(axes.flat, panels):
    pick = [(float(k.split("@")[1]) * factor, v) for k, v in data.items() if k.startswith(fault + "@")]
    x = [p[0] for p in pick]
    ax.plot(x, [p[1]["detected_at_end"] for p in pick], color=BLUE, lw=2, marker="o", ms=5, label="Detected")
    ax.plot(x, [p[1]["named_exactly"] for p in pick], color=ORANGE, lw=2, marker="^", ms=5, label="Named exactly")
    ax.set_xlabel(label)
    ax.set_ylim(-0.05, 1.08)
for ax in axes[:, 0]:
    ax.set_ylabel("Fraction of runs")
fig.tight_layout()
fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.05))
save(fig, "fault_sizes.png")
