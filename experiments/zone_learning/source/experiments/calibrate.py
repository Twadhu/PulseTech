"""Smallest error bound per machine lifetime under which "no fault ever" stays consistent.

This is the nonconformity score behind the calibration. Development seeds only.
"""
import argparse
import json
from multiprocessing import Pool

from bench import *
from closure import plant
from lifetime import cases, tour

from zone.engine import SCALE, fresh_zone, run_channel  # noqa: F401
from zone.front import observe


def lives(seed, mismatch=False):
    machines, crec, model = common.fleet(seed, mismatch=mismatch)
    book, plans = cases(), []
    for name in ("A_healthy", "E_healthy", "F_stay_healthy"):
        for m in range(5):
            plans.append({"machine": m, "seed": [seed, 9, m], "sessions": tour(book[name]["tour"]), "fault": book[name]["fault"],
                          "loss": 0.05 * mismatch, "delayed": mismatch, "ambient_wave": 4.0 if mismatch else 1.0})
    return crec, plant.simulate(machines, plans), model


def score(x, label, y, aid, lip, step):
    """min eps: |y_a - y_b| <= 2 eps + aid_a + aid_b + lip |dx| + step [label differs], over all pairs. Exact for f = 0."""
    worst = 0.0
    for i in range(0, len(y), 200):
        s = slice(i, i + 200)
        need = np.abs(y[s, None] - y) - aid[s, None] - aid - lip * np.abs(x[s, None] - x) - step * (label[s, None] != label)
        worst = max(worst, float(need.max()))
    return worst / 2


def window_score(q, x, label, aid, lip, step):
    """Smallest eps for the cooling intervals, by bisection: every pair of intervals must overlap up to the context bound."""
    room = lip * np.abs(x[:, None] - x) + step * (label[:, None] != label)

    def consistent(eps):
        mid, half = Z.conductance_interval(q[:, 2], q[:, 3], eps, aid)
        return ((mid - half)[:, None] - (mid + half) <= room).all()

    low, high = 0.0, 0.6
    for _ in range(11):
        mid = (low + high) / 2
        low, high = (low, mid) if consistent(mid) else (mid, high)
    return high


def job(args):
    seed, config, mismatch = args
    crec, rec, model = lives(seed, mismatch)
    monitor = Z.ZoneMonitor(Z.settings_from(config)).commission(crec, model)
    first = observe(crec, model, heat_window=monitor.spans)
    out = []
    for r, rows in enumerate(observe(rec, model, heat_window=monitor.spans)):
        m, line = rec.machine[r], []
        for c, ch in enumerate(monitor.settings.channels()):
            q = np.vstack([first[m], rows])
            q = q[q[:, 1] == c]
            q = q[monitor._use(c, q)]
            x, label = monitor._context(c, q)
            value, half = monitor._interval(c, q)
            y = value - monitor.slope[m][c] * (x - 40)
            line.append([score(x, label, y, half, ch.lipschitz * f, ch.label_step) for f in (0.5, 1, 2)])
        for span, _, aid in monitor.settings.windows:  # each window length on its own
            z = q[:, 7] == span
            line.append([window_score(q[z], x[z], label[z], aid, ch.lipschitz * f, ch.label_step) for f in (0.5, 1, 2)])
        line.append([float(np.abs(rows[rows[:, 1] == 5][3:, 2]).max())] * 3)
        out.append(line)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="101,102,103,104,105,106")
    p.add_argument("--mismatch", action="store_true")
    p.add_argument("--output")
    a = p.parse_args()
    config = config_file()["zone"]
    with Pool(4) as pool:
        S = np.concatenate(pool.map(job, [(int(s), config, a.mismatch) for s in a.seeds.split(",")], chunksize=1))
    names = ["offset", "emf", "friction", "resistance", "cooling"] + [f"window {w[0]}" for w in config["windows"]] + ["jump"]
    for c, n in enumerate(names):
        print(n, "eps needed with half / stated / double slope bound: max", S[:, c].max(0).round(4), " median", np.median(S[:, c], 0).round(4))
    if a.output:
        per_machine = S[:, :, 1].reshape(-1, 3, 5, len(names)).max(1).reshape(-1, len(names))
        Path(a.output).write_text(json.dumps({"seeds": a.seeds, "per_machine_worst": per_machine.tolist(), "channels": names}) + "\n")


if __name__ == "__main__":
    main()
