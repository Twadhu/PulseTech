"""Figures from results/experimental_results.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
D = json.loads((ROOT / "results/experimental_results.json").read_text())
INK, MUTED, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#9a9a9a"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
NAMES = {"passive": "Passive anchored", "fixed": "Fixed programme", "fixed+stop": "Fixed, early stop", "heuristic": "Heuristic excitation", "cheapest": "Cheapest first",
         "D-optimal": "D-optimal", "greedy information": "Greedy information", "witness": "Witness cuts"}


def save(name):
    plt.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()


KEY = {"passive": "A", "fixed": "B", "fixed+stop": "B2", "heuristic": "C", "cheapest": "C2", "D-optimal": "D", "greedy information": "D2", "witness": "E"}


def tradeoff():
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0), sharey=True)
    for ax, (suite, title) in zip(axes, (("main", "All experiments"), ("notools", "No reference instruments"), ("limited", "Coupled motor only"))):
        for p, m in D["suites"][suite]["table"].items():
            c = BLUE if p == "witness" else ORANGE if p == "greedy information" else GREY
            x, y = m["cost"], 100 * m["solved"]
            ax.plot(x, y, "o", ms=8, color=c, mec="white", mew=1.2, zorder=3)
            left = p == "witness" or (p == "fixed+stop" and suite == "limited")
            ax.annotate(KEY[p], (x, y), (-7 if left else 7, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=8.5, color=INK)
        ax.set_title(title), ax.set_xlabel("mean cost, points")
        ax.set_xlim(-2, 40), ax.set_ylim(0, 100)
        ax.grid(color=GRID, lw=.6), ax.tick_params(length=0)
    axes[0].set_ylabel("exact causes named, %")
    plt.tight_layout()
    fig.text(.5, -.05, "    ".join(f"{KEY[p]}  {NAMES[p]}" for p in KEY if p in ("passive", "fixed", "fixed+stop", "heuristic")), ha="center", fontsize=8.5, color=INK)
    fig.text(.5, -.11, "    ".join(f"{KEY[p]}  {NAMES[p]}" for p in KEY if p in ("cheapest", "D-optimal", "greedy information", "witness")), ha="center", fontsize=8.5, color=INK)
    save("tradeoff.png")


def scenarios():
    S = D["suites"]["main"]["scenarios"]
    names = list(S)[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for k, n in enumerate(names):
        a, b = 100 * S[n]["witness"]["solved"], 100 * S[n]["greedy information"]["solved"]
        f = 100 * S[n]["fixed+stop"]["solved"]
        ax.plot([min(a, b, f), max(a, b, f)], [k, k], color=GRID, lw=2, zorder=1)
        ax.plot(f, k, "s", ms=7, color=GREY, mec="white", mew=1, zorder=2, label="Fixed, early stop" if not k else None)
        ax.plot(b, k + .12, "D", ms=7, color=ORANGE, mec="white", mew=1, zorder=3, label="Greedy information" if not k else None)
        ax.plot(a, k - .12, "o", ms=8, color=BLUE, mec="white", mew=1, zorder=4, label="Witness cuts" if not k else None)
    ax.set_yticks(range(len(names)), names), ax.set_xlim(-2, 103), ax.tick_params(length=0)
    ax.set_xlabel("exact causes named, % of machines"), ax.grid(axis="x", color=GRID, lw=.6)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    save("scenarios.png")


def separation():
    d = D["distinctions"]
    pairs = list(dict.fromkeys(r["pair"] for r in d["rows"]))
    M = np.array([np.median([r["single"] for r in d["rows"] if r["pair"] == p], 0) for p in pairs])
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    ax.spines[:].set_visible(False)
    steps = [0, 1, 3, 8, 18.4, 1e9]
    ramp = ["#f6f8fb", "#d5e5f9", "#a6c8f2", "#5f9de8", "#1b64be"]
    for x in range(len(pairs)):
        for y in range(M.shape[1]):
            v = M[x, y]
            level = np.searchsorted(steps, v, side="right") - 1
            ax.add_patch(plt.Rectangle((x + .03, y + .03), .94, .94, color=ramp[level]))
            ax.text(x + .5, y + .5, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=7.6, color="white" if level >= 3 else INK)
    ax.set_xlim(0, len(pairs)), ax.set_ylim(M.shape[1], 0)
    ax.set_yticks(np.arange(M.shape[1]) + .5, d["experiments"])
    ax.xaxis.tick_top(), ax.set_xticks(np.arange(len(pairs)) + .5, [{"magnet | encoder scale, friction baseline lost": "magnet or\nencoder,\nfriction\nreference\nlost", "resistance | thermistor (hot copper)": "resistance\nor hot\ncopper"}.get(p, p.replace(" | ", "\nor ").replace("warm surroundings", "warm\nsurround-\nings").replace("encoder scale", "encoder\nscale").replace("unknown load", "unknown\nload").replace("current ", "current\n")) for p in pairs], fontsize=7.6)
    ax.tick_params(length=0)
    save("separation.png")


def synergy():
    d = D["distinctions"]
    rows = [r["synergy"] for r in d["rows"] if "lost" in r["pair"] and r["synergy"] and set(r["synergy"][:2]) == {"idle coast-down", "idle, two speeds"}]
    m = np.median([[r[2], r[3], r[4]] if r[0] == "idle coast-down" else [r[3], r[2], r[4]] for r in rows], 0)
    fig, ax = plt.subplots(figsize=(5.6, 1.9))
    ax.barh(range(3), m, height=.5, color=[GREY, GREY, BLUE])
    for k, v in enumerate(m):
        ax.text(v - .3 if v > 5 else v + .3, k, f"{v:.1f}", va="center", ha="right" if v > 5 else "left", fontsize=9, color="white" if v > 5 else INK)
    ax.axvline(D["distinctions"]["enough"], color=INK, lw=.8, ls=(0, (4, 3)))
    ax.text(D["distinctions"]["enough"] - .2, -.62, "5% error guaranteed", fontsize=7.6, color=MUTED, ha="right")
    ax.set_yticks(range(3), ["idle coast-down alone", "idle at two speeds alone", "both together"]), ax.invert_yaxis()
    ax.set_xlabel("least separation, magnet or encoder"), ax.tick_params(length=0), ax.set_xlim(0, max(22, m.max() * 1.1))
    save("synergy.png")
    return len(rows), m


def certificate():
    r = D["certificate_bound"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    for ax, (x, y, t) in zip(axes, (("bound_nonlinear", "model_error", "Inference model"), ("bound_one_sweep", "plant_error", "Full simulator"))):
        ax.plot([0, 50], [0, 50], color=INK, lw=.8)
        ax.plot([100 * q[x] for q in r], [100 * q[y] for q in r], "o", ms=6, color=BLUE, mec="white", mew=.8, alpha=.85)
        ax.set_title(t), ax.set_xlabel("stated lower bound on the error, %"), ax.grid(color=GRID, lw=.6), ax.tick_params(length=0)
        ax.set_xlim(0, 52), ax.set_ylim(0, 65)
    axes[0].set_ylabel("error of the best test, %")
    axes[0].text(30, 14, "below the line:\nbound violated", fontsize=8, color=MUTED)
    plt.tight_layout()
    save("certificate.png")


if __name__ == "__main__":
    tradeoff(), scenarios(), separation(), certificate()
    print("synergy", synergy())
