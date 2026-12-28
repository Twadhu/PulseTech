"""Report figures from the machine-readable results. No numbers are typed in here."""

import json

from common import *
from lifetime import A, FULL, S, cases

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from closure import baselines as BL

OUT = ROOT / "results/figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})
load = lambda n: json.loads((ROOT / "results" / n).read_text())  # noqa: E731


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. One machine: what each learner calls healthy, what it calls fault.
seed, machine = 60011, 0
machines, crec, model = fleet(seed)
config = load("../configs/closure.json")["closure"]
fault = cases()["B_friction"]["fault"]
rec = plant.simulate(machines, [{"machine": machine, "seed": [seed, 9, machine], "sessions": tour(A), "fault": fault}])
monitor = L.ClosureMonitor(L.ClosureSettings(**config)).commission(crec, model)
monitor.score(rec)
raw = L.run(rec, model, L.FROZEN)
_, regress, _ = BL.follow(raw, L.features(rec), L.FROZEN.base.margin, **BL.CONVENTIONAL["context_gated"])
theta = model["theta"][machine]
total = np.log(np.maximum(rec.drag[0], 1e-9) / (np.exp(theta[2]) + np.exp(theta[3]) * np.maximum(rec.data["w"][0], 0)))[::KEEP]
wear = rec.fault[0, 2, ::KEEP]
hours = np.arange(len(wear)) * KEEP / 3600
use = (~(rec.idle | rec.zero))[0, ::KEEP]
blank = lambda x: np.where(use, x, np.nan)  # noqa: E731
fig, axes = plt.subplots(2, 1, figsize=(6.8, 4.6), sharex=True)
ax = axes[0]
ax.plot(hours, blank(total - wear), color=GRAY, lw=2, label="True healthy friction")
ax.plot(hours, blank(regress[0, :, 2]), color=ORANGE, lw=2, label="Gated context regression")
ax.plot(hours, blank(monitor.results[0].ref[0, :, 2]), color=BLUE, lw=2, label="Closure learning")
ax.set(title="Learned as healthy", ylabel="Log friction change")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax = axes[1]
ax.plot(hours, wear, color=GRAY, lw=2, label="True wear")
ax.plot(hours, raw.mean[0, :, 2], color=AQUA, lw=2, label="Frozen reference")
ax.plot(hours, monitor.results[0].mean[0, :, 2], color=BLUE, lw=2, label="Closure learning")
ax.set(title="Reported as wear", ylabel="Log friction change", xlabel="Operating hours")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
for k, name in enumerate(A.split()):
    for ax in axes:
        if name != "base":
            ax.axvspan(k * S / 3600, (k + 1) * S / 3600, color=INK, alpha=0.05, lw=0)
    if name != "base":
        axes[0].text((k + 0.5) * S / 3600, 1.0, name, transform=axes[0].get_xaxis_transform(), ha="center", va="top",
                     fontsize=6.5, color=MUTED)
axes[1].set_xlim(0, FULL / 3600)
save(fig, "timeline.png")

# 2. Adaptation against assimilation.
table = load("lifetime_heldout.json")["summary"]
LABEL = {"frozen": "Frozen", "unrestricted": "Unrestricted", "gated": "Gated", "dual_memory": "Dual memory",
         "context_gated": "Context regression, gated", "context_ungated": "Context regression", "adaptive_kalman": "Adaptive Kalman",
         "closure": "Closure learning"}
OFFSET = {"frozen": (6, 5), "unrestricted": (-6, 6), "gated": (7, 0), "dual_memory": (7, 0), "context_gated": (0, -14),
          "context_ungated": (0, 7), "adaptive_kalman": (7, 0), "closure": (8, 5)}
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=True)
for ax, case, title in ((axes[0], "B_friction", "Contexts are revisited"), (axes[1], "F_stay_fault", "Seven sessions, no return")):
    for m, text in LABEL.items():
        q = table[m]
        x = 100 * q["A_healthy"]["adaptation_error"][0]
        after = q[case]["peak_ratio"] if case == "F_stay_fault" else q[case]["assimilation_ratio"][0]
        y = 100 * after
        ax.scatter(x, y, s=52, color=BLUE if m == "closure" else GRAY, edgecolor="white", linewidth=1, zorder=3, clip_on=False)
        if ax is axes[0] or m in ("closure", "frozen"):
            ax.annotate(text, (x, y), OFFSET[m], textcoords="offset points", fontsize=7.5, color=INK,
                        ha="center" if OFFSET[m][0] == 0 else "right" if OFFSET[m][0] < 0 else "left")
    ax.set(title=title, xlabel="Healthy adaptation error (%)", xlim=(0, 24), ylim=(0, 100))
axes[0].set_ylabel("Fault learned as healthy (%)")
save(fig, "pareto.png")

# 3. Alarms on healthy machines by session.
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
per = load("lifetime_heldout.json")["per_seed"]
for ax, case, title in ((axes[0], "A_healthy", "Mixed tour"), (axes[1], "E_healthy", "Seven contexts, visited twice")):
    names = [n[:9] for n, _ in tour(cases()[case]["tour"])]
    for m, color, label in (("frozen", GRAY, "Frozen reference"), ("closure", BLUE, "Closure learning")):
        y = np.mean([np.mean(r["methods"][m][case]["alarm_by_session"], 0) for r in per], 0)
        ax.plot(range(14), 100 * y, color=color, lw=2, marker="o", ms=6, mec="white", label=label)
    ax.set_xticks(range(14), names, rotation=90, fontsize=7)
    ax.set_title(title)
axes[0].set_ylabel("False alarm time (%)")
axes[0].legend(frameon=False, loc="upper left")
save(fig, "healthy_alarms.png")

# 4. Matched episodes: missed fault time.
ep = load("episodes_heldout.json")["summary"]
names = ["resistance_gradual", "friction_gradual", "current_drift", "temperature_drift", "cooling_abrupt"]
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for k, (m, color, label) in enumerate((("frozen", GRAY, "Frozen anchored"), ("closure", BLUE, "Closure learning"))):
    v = [100 * ep[m]["scenarios"][n]["missed"] for n in names]
    x = np.arange(len(names)) + (k - 0.5) * 0.38
    ax.bar(x, v, width=0.36, color=color, label=label)
    for a, h in zip(x, v, strict=True):
        ax.text(a, h + 1.2, f"{h:.0f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(len(names)), [n.replace("_", "\n") for n in names])
ax.set(ylabel="Missed fault time (%)", ylim=(0, 100))
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper left")
save(fig, "episodes.png")
