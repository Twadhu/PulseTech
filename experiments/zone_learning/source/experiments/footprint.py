"""Operations, memory and updates of the zone engine, counted on real observation streams. No hardware is measured."""
import sys

from bench import *
from lifetime import cases, tour

from zone.engine import INF, SCALE, elapse


def counted_tighten(D, n, a, b, c, ops):
    ops["compare"] += 2
    if c + D[b, a] < 0:
        return False
    if c >= D[a, b]:
        return True
    ops["effective"] += 1
    for i in range(n):
        ops["compare"] += 1
        if D[i, a] >= INF:
            continue
        ops["add"] += 1
        left = D[i, a] + c
        for j in range(n):
            ops["add"] += 1
            ops["compare"] += 2
            if D[b, j] < INF and left + D[b, j] < D[i, j]:
                D[i, j] = left + D[b, j]
                ops["write"] += 1
    return True


if __name__ == "__main__":
    seed = int(sys.argv[1])
    machines, crec, model = common.fleet(seed)
    from closure import plant
    book = cases()
    rec = plant.simulate(machines, [{"machine": m, "seed": [seed, 9, m], "sessions": tour(book["A_healthy"]["tour"]),
                                     "fault": book["A_healthy"]["fault"]} for m in range(5)])
    monitor = Z.ZoneMonitor(Z.settings_from(config_file()["zone"])).commission(crec, model)
    monitor.score(rec)
    hours = rec.data["V"].shape[1] / 3600
    out = {"simulated_hours": hours, "channels": {}}
    for c, name in ((2, "friction"), (4, "cooling")):
        n = 2 + int(monitor.cells[:, c].max())
        out["channels"][name] = {"cells_in_use_max": n - 2, "observations_per_hour": float(monitor.seen[:, c].mean() / hours),
                                 "observations_that_changed_knowledge_fraction": float(monitor.commits[:, c].mean() / monitor.seen[:, c].mean() / 2),
                                 "worst_case_adds_per_observation": 2 * 2 * (n + n * n), "bytes_int16_matrix_both_directions": 2 * 2 * n * n,
                                 "bytes_int16_capacity_24_cells": 2 * 2 * 26 * 26}
    # Real counts on a synthetic stream of the same size, 16-bit range asserted at every write.
    rng, n = np.random.default_rng(0), 2 + int(monitor.cells[:, 2].max())
    D = np.full((n, n), INF, np.int64)
    np.fill_diagonal(D, 0)
    D[0, 1] = D[1, 0] = 0
    h = rng.integers(-400, 400, n - 2)
    for a in range(2, n):
        D[a, 0] = D[0, a] = 4096
        for b in range(2, n):
            if a != b:
                D[a, b] = 900
    from zone.engine import close
    D = D.astype(np.int32)
    close(D, n)
    total, f = {"compare": 0, "add": 0, "write": 0, "effective": 0}, 0
    for k in range(400):
        f += int(rng.integers(0, 4))
        elapse(D, n, INF)
        c = 2 + int(rng.integers(n - 2))
        y = int(h[c - 2] + f + rng.integers(-100, 101))
        assert counted_tighten(D, n, 1, c, y + 100, total) and counted_tighten(D, n, c, 1, -(y - 100), total)
        assert np.abs(D).max() < 2**15
    out["counted_average_per_observation_one_direction"] = {k: v / 400 for k, v in total.items()}
    out["counted_matrix_size"] = n
    print(json.dumps(out, indent=1))
    Path(sys.argv[2]).write_text(json.dumps(out) + "\n")
