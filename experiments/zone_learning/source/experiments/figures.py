"""Figures for the report, from the stored results and one replayed machine."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench import *  # noqa: E402

INK, MUT, GRID = "#191919", "#5a5a5a", "#e3e3e3"
BLUE, AQUA, ORANGE, GREY = "#2a78d6", "#1baf7a", "#eb6834", "#8a8a8a"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUT, "xtick.color": MUT,
                     "ytick.color": MUT, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
OUT = HERE / "results/figures"


def save(f, name):
    f.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(f)


def trace(seed=71011, machine=0):
    from closure import plant
    from lifetime import cases, tour
    machines, crec, model = common.fleet(seed)
    book = cases()
    names = ("A_healthy", "B_friction", "F_step_on_arrival")
    rec = plant.simulate(machines, [{"machine": machine, "seed": [seed, 9, machine], "sessions": tour(book[n]["tour"]), "fault": book[n]["fault"]}
                                    for n in names])
    mon = Z.ZoneMonitor(Z.settings_from(config_file()["zone"])).commission(crec, model)
    mon.score(rec)
    f, ax = plt.subplots(2, 3, figsize=(9.2, 4.6), sharex=True, sharey="row", gridspec_kw={"hspace": 0.12, "wspace": 0.08})
    for k, (n, title) in enumerate(zip(names, ("Healthy life, changing contexts", "Slow wear", "Sudden wear on arrival in a new context"))):
        h = np.arange(mon.healthy.shape[1]) * 5 / 3600
        lo, hi = mon.healthy[k, :, 2].T
        true = rec.fault[k][2][::5]
        a, b = ax[0, k], ax[1, k]
        a.fill_between(h, lo, hi, color=BLUE, alpha=0.3, lw=0, label="Certified healthy interval")
        a.axhline(0, color=MUT, lw=0.8)
        a.set_title(title, fontsize=9.5, loc="left", color=INK)
        b.plot(h, true, color=ORANGE, lw=1.6, label="True wear")
        b.plot(h, np.maximum(mon.proven[k, :, 2, 0], 0), color=BLUE, lw=1.6, label="Proven wear (lower bound)")
        b.axhline(config_file()["zone"]["friction"]["margin"], color=MUT, lw=1, ls="--", label="Healthy margin")
        b.set_xlabel("Hours")
    ax[0, 0].set_ylabel("Friction against\nits commissioned law, log")
    ax[1, 0].set_ylabel("Wear, log")
    ax[0, 0].legend(frameon=False, fontsize=7.6, loc="upper left")
    ax[1, 0].legend(frameon=False, fontsize=7.6, loc="upper left")
    ax[0, 0].set_ylim(-0.25, 0.4)
    save(f, "trace.png")


def missed():
    d = json.loads((HERE / "results/lifetime_fresh.json").read_text())["summary"]
    names = [("B_friction", "Slow wear"), ("F_stay_fault", "Wear, long stay"), ("F_step_on_arrival", "Step on arrival"),
             ("D_repaired", "Faults around a repair"), ("B_cooling", "Slow cooling loss"), ("B_resistance", "Slow winding fault"),
             ("B_magnet", "Slow magnet loss"), ("B_current_sensor", "Slow current sensor")]
    names = [(k, v) for k, v in names if k in d["closure"]]
    f, ax = plt.subplots(figsize=(8.8, 3.3))
    series = (("closure", "Closure learning", GREY), ("ablate_zone", "Zones and charts", BLUE), ("ablate_ewma", "EWMA only", ORANGE))
    x = np.arange(len(names))
    for j, (m, label, color) in enumerate(series):
        v = [100 * d[m][k]["missed"] for k, _ in names]
        bars = ax.bar(x + (j - 1) * 0.27, v, 0.25, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f", fontsize=7.4, color=INK, padding=1)
    ax.set_xticks(x, [v.replace(" ", "\n", 1) for _, v in names], fontsize=8)
    ax.set_ylabel("Fault time without alarm, %")
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=8.4)
    save(f, "missed.png")


def limits():
    s = json.loads((HERE / "results/falsify_fresh.json").read_text())["studies"]
    f, ax = plt.subplots(1, 3, figsize=(9.2, 2.9), gridspec_kw={"wspace": 0.28})
    b = s["bounds"]["mean"]
    x = [float(k) for k in b]
    for key, color, style, label in (("false_alarm_cooling", ORANGE, "-", "Cooling: false alarms"), ("missed_cooling", ORANGE, "--", "Cooling: missed"),
                                     ("false_alarm_friction", BLUE, "-", "Friction: false alarms"), ("missed_friction", BLUE, "--", "Friction: missed")):
        ax[0].plot(x, [100 * v[key] for v in b.values()], style, marker="o", color=color, lw=1.7, ms=4, label=label)
    ax[0].set(xlabel="Stated bound / calibrated bound", ylabel="% of time", ylim=(-3, 135), yticks=range(0, 101, 25))
    ax[0].set_title("Wrong error bound", fontsize=9.5, loc="left")
    d = s["drift"]["mean"]
    x = [0, 2, 4, 8]
    for leak, color, label in ((0.0, BLUE, "Zone as frozen"), (0.002, AQUA, "Zone slowly widened")):
        ax[1].plot(x, [100 * d[f"walk {v} per session, leak {leak}"]["false_alarm"] for v in (0.0, 0.02, 0.04, 0.08)], "o-", color=color, lw=1.7, ms=4, label=label)
    ax[1].set(xlabel="Random healthy drift per session, %", ylabel="False alarms, % of time", ylim=(-3, 103))
    ax[1].set_title("Healthy value wanders", fontsize=9.5, loc="left")
    for bound, color in (("0.006", BLUE), ("0.02", AQUA)):
        h = s["hidden"]["mean"][f"stopped, slope bound {bound}"]
        ax[2].plot([int(k) for k in h], [100 * v["wear"] for v in h.values()], "o-", color=color, lw=1.7, ms=4, label=f"Slope bound {bound} per °C")
    ax[2].set(xlabel="Fall in ambient temperature, °C", ylabel="Wear reported, % of time", ylim=(-3, 135), yticks=range(0, 101, 25))
    ax[2].set_title("Wear hidden during a stop", fontsize=9.5, loc="left")
    for a, where in zip(ax, ("upper right", "upper left", "upper right")):
        a.legend(frameon=False, fontsize=7.2, loc=where, ncol=2 if a is ax[0] else 1, columnspacing=0.8, handlelength=1.6)
    save(f, "limits.png")


if __name__ == "__main__":
    for n in sys.argv[1:] or ("trace", "missed", "limits"):
        globals()[n]()
