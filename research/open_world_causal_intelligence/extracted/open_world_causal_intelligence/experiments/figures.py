"""Figures from results/open_world_causal_results.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
D = json.loads((ROOT / "results/open_world_causal_results.json").read_text())
INK, MUTED, GRID, BLUE, GREY = "#191919", "#5a5a5a", "#e4e4e4", "#2a78d6", "#9a9a9a"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
NAMES = {"falsify": "Proposed: reject every rival", "long": "Proposed, 10 experiments", "information": "Proposed claims, greedy planner", "closed greedy": "Closed library, new menu",
         "open-set rejection": "Open-set rejection", "old greedy": "Previous greedy", "old witness": "Previous witness cuts", "residual bank": "Residual bank",
         "sparse identification": "Sparse identification", "bounded memory": "Proposed, bounded memory"}


def save(name):
    plt.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()


order = [m for m in NAMES if m in D["tables"]["world_a"]]
fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.5), sharey=True)
for ax, (group, key, title) in zip(axes, (("held-out unknowns", "confident_error", "Unlisted faults:\nconfident errors, %"), ("held-out unknowns", "right_place", "Unlisted faults:\nright component, %"),
                                          ("known faults", "exact", "Known faults:\nexact causes, %"))):
    for y, m in enumerate(order):
        v, lo, hi = (100 * q for q in D["tables"]["world_a"][m][group][key])
        c = BLUE if m == "falsify" else GREY
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(v, y, "o", ms=8, color=c, mec="white", mew=1.5)
        ax.text(min(hi + 3, 104), y, f"{v:.0f}", va="center", color=INK, fontsize=8.5)
    ax.set_title(title); ax.set_xlim(-3, 112); ax.set_xticks([0, 50, 100]); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order]); axes[0].invert_yaxis()
plt.tight_layout(w_pad=1.5); save("methods.png")

F = D["families"]["world_a"]["falsify"]
G = [f for f in F if not f.startswith("healthy") and f in D["families"]["world_b"]["falsify"]]
from sys import path
path.insert(0, str(ROOT / "src"))
from openw import faults  # noqa: E402
split = {f.name: (f.split, f.benign) for f in faults.KNOWN + faults.FAMILIES}
G = [f for f in F if split[f][0] == "held-out"]
KEYS = [("right place, nature named", ("exact", "qualified"), "#2a78d6"), ("right place only", ("localised",), "#86b6ef"), ("only 'nothing fits'", ("detected",), "#cde2fb"),
        ("left open", ("open",), "#e1e0d9"), ("confident error", ("wrong", "missed", "false alarm", "partial"), "#d03b3b")]
fig, ax = plt.subplots(figsize=(8.2, 5.0))
for y, f in enumerate(G):
    n, x = sum(F[f].values()), 0
    for name, ks, c in KEYS:
        v = 100 * sum(F[f].get(k, 0) for k in ks) / n
        ax.barh(y, v, left=x, color=c, height=.68, edgecolor="white", lw=1.5, label=name if y == 0 else None)
        if v >= 9:
            ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if c in ("#2a78d6", "#d03b3b") else INK)
        x += v
ax.set_yticks(range(len(G)), G); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([]); ax.tick_params(length=0); ax.spines["bottom"].set_visible(False)
ax.legend(ncols=5, loc="lower left", bbox_to_anchor=(-.02, 1.0), frameon=False, fontsize=8, handlelength=1, columnspacing=1.2)
save("families.png")

S = D["geometry"]
ramp = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#86b6ef", "#1c5cab"])
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.1), sharey=True)
for ax, (k, t) in zip(axes, (("same_with_the_passive_record_only", "Watching only"), ("share_of_random_material_laws_separated", "All permitted experiments"))):
    T = S[k]; C = list(T)
    Z = np.array([[100 * T[a].get(b, np.nan) for b in C] for a in C])
    ax.imshow(np.ma.masked_invalid(Z), cmap=ramp, vmin=0, vmax=100)
    for i in range(len(C)):
        for j in range(len(C)):
            if i != j:
                ax.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=7.5, color="white" if Z[i, j] > 60 else INK)
    ax.set_xticks(range(len(C)), C, rotation=45, ha="right"); ax.set_yticks(range(len(C)), C); ax.set_title(t); ax.tick_params(length=0); ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("... told from any law of this component")
axes[0].set_ylabel("random unknown law at ...")
plt.tight_layout(); save("separation.png")

fig, ax = plt.subplots(figsize=(6.6, 3.3))
R = D["risk_coverage"]
style = {"falsify": (BLUE, "Proposed", "-"), "closed greedy": ("#eb6834", "Closed library, sorted by misfit\n(open-set rejection)", "-"), "residual bank": ("#4a3aa7", "Residual bank, sorted by misfit", "-")}
for m, (c, name, ls) in style.items():
    P = 100 * np.array(R[m]); ax.plot(P[:, 0], P[:, 1], color=c, lw=2); ax.plot(*P[-1], "o", ms=8, color=c, mec="white", mew=1.5)
    ax.annotate(name, P[-1], xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5)
ax.set_xlabel("Coverage: share of cases with a definite statement, %"); ax.set_ylabel("Confident errors among them, %"); ax.set_xlim(0, 135); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(0)
ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0)
save("risk_coverage.png")
