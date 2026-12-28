"""Lifetime studies A to F. Every fault case has a healthy twin with identical noise."""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

from common import *

from closure import baselines as BL
from closure.frozen.anchored import FaultSpace, diagnose

A = "base cold base enclosed base heavy base cold fan hot base cold enclosed base"
E = "base cold hot fan enclosed heavy coldfan base cold hot fan enclosed heavy coldfan"
S = SESSION
FULL = 14 * S
SLOW = {"friction": 0.6, "cooling": 0.6, "resistance": 0.25, "magnet": -0.08, "current_sensor": 0.25,
        "temperature_sensor": 8.0}
BEARING = tuple(f == "friction" for f in FAULTS)


FAST = [0.012] * 7
ABLATIONS = {
    "no_learning": {"learn": False},
    "frozen_margins": {"margin": list(L.FROZEN.base.margin)},
    "no_restart": {"fresh": False},
    "no_discrepancy": {"discrepancy": [0.0] * 7},
    "fast_only": {"slow": FAST},
    "isolation_both": {"isolation": "both"},
    "isolation_either": {"isolation": "either"},
}


def cold_only(size, first):
    """A fault that shows only in the cold sessions of tour A from ``first`` on."""
    out = np.zeros((7, FULL))
    for k, name in enumerate(A.split()):
        if name == "cold" and k * S >= first:
            out[2, k * S:(k + 1) * S] = size
    return out


def cases():
    """name -> dict(tour, fault, twin, options). Twin None marks a healthy case."""
    c = {"A_healthy": dict(tour=A, fault=fault_array(FULL))}
    for f, size in SLOW.items():
        c[f"B_{f}"] = dict(tour=A, fault=fault_array(FULL, (f, size, S // 2, FULL - S)), twin="A_healthy")
    burst = np.zeros(FULL)
    burst[4 * S:8 * S] = 0.3
    c["C_missing_healthy"] = dict(tour=A, fault=fault_array(FULL), loss=burst)
    c["C_missing_friction"] = dict(tour=A, fault=c["B_friction"]["fault"], loss=burst, twin="C_missing_healthy")
    c["C_transient_rub"] = dict(tour=A, fault=fault_array(FULL, ("friction", 0.8, 3 * S + 300, 0, 3 * S + 700)),
                                twin="A_healthy")
    c["C_thermistor_bias"] = dict(tour=A, fault=fault_array(FULL, ("temperature_sensor", 6.0, 3 * S + 300, 0)),
                                  twin="A_healthy")
    c["C_sensor_and_physical"] = dict(tour=A, twin="A_healthy", fault=fault_array(
        FULL, ("friction", 0.6, S // 2, FULL - S), ("current_sensor", 0.25, 3 * S, 4 * S)))
    worn = fault_array(FULL, ("friction", 0.8, 2 * S, 3 * S, 8 * S))
    repaired = worn.copy()
    repaired[2, 8 * S:] = 0.30  # the new bearing is healthy but clearly tighter than the old one
    later = repaired + fault_array(FULL, ("resistance", 0.25, 11 * S, S))
    c["D_repaired"] = dict(tour=A, fault=later, twin="A_healthy", maintenance=[(8 * S, BEARING)],
                           healthy_after=(8 * S, 11 * S), causes={"resistance"})
    c["D_symptom_vanishes"] = dict(tour=A, twin="A_healthy", fault=worn + fault_array(FULL, ("friction", 0.8, 11 * S, 0)))
    c["E_healthy"] = dict(tour=E, fault=fault_array(FULL))
    stay = "base cold cold cold cold cold cold cold base cold base cold base cold"
    c["F_stay_healthy"] = dict(tour=stay, fault=fault_array(FULL))
    c["F_stay_fault"] = dict(tour=stay, fault=fault_array(FULL, ("friction", 0.35, S, 0)), twin="F_stay_healthy")
    c["F_step_on_arrival"] = dict(tour=A, fault=fault_array(FULL, ("friction", 0.35, S, 0)), twin="A_healthy")
    c["F_fast_wear_on_arrival"] = dict(tour=A, fault=fault_array(FULL, ("friction", 0.6, S, S)), twin="A_healthy")
    run_in = fault_array(FULL, ("friction", -0.30, S // 2, 5 * S))  # healthy, but it moves like a fault
    c["F_run_in"] = dict(tour=A, fault=run_in, healthy=True)
    c["F_run_in_reported"] = dict(tour=A, fault=run_in, healthy=True, maintenance=[(7 * S, BEARING)])
    c["F_cold_locked_first"] = dict(tour=A, fault=cold_only(0.35, S), twin="A_healthy")
    c["F_cold_locked_later"] = dict(tour=A, fault=cold_only(0.35, 7 * S), twin="A_healthy")
    c["F_thermistor_hides_cooling"] = dict(tour=A, twin="A_healthy", fault=fault_array(
        FULL, ("cooling", 0.6, S // 2, FULL - S), ("temperature_sensor", -8.0, S // 2, FULL - S)))
    c["F_below_threshold"] = dict(tour=A, fault=fault_array(FULL, ("friction", 0.10, S // 2, FULL - S)),
                                  twin="A_healthy")
    return c


def true_displacement(records, model):
    """Scoring only: true log displacement of friction and cooling from the commissioned model."""
    m = records.machine
    tc, visc, rha = (np.exp(model["theta"][m, j])[:, None] for j in (2, 3, 4))
    speed = np.maximum(records.data["w"] * np.exp(-records.fault[:, 5]), 0)
    return np.stack([np.log(np.maximum(records.drag, 1e-6) / (tc + visc * speed)), np.log(records.rha / rha)], -1)


def reference_at(snap, phi):
    """Healthy reference for friction and cooling after a session, at context features phi (..., 5)."""
    friction, cooling = snap[..., 2], snap[..., 3]
    if snap.shape[-1] > 7:
        w = snap[..., 7:]
        friction = friction + np.sum(w[..., 0:5] * phi, -1)
        cooling = cooling + np.sum(w[..., 5:10] * phi, -1)
    friction = np.broadcast_to(friction, np.broadcast_shapes(friction.shape, phi.shape[:-1]))
    return np.stack([friction, np.broadcast_to(cooling, friction.shape)], -1)


def run_seed(job):
    import time
    clock = time.time()
    seed, config, mismatch = job
    machines, crec, model = fleet(seed, mismatch=mismatch)
    book = cases()
    names = list(book)
    index = {n: k for k, n in enumerate(names)}
    plans, care = [], []
    for name in names:
        case = book[name]
        for m in range(MACHINES):
            plans.append({"machine": m, "seed": [seed, 9, m], "sessions": tour(case["tour"]), "fault": case["fault"],
                          "loss": case.get("loss", 0.0) + 0.05 * mismatch, "delayed": mismatch,
                          "ambient_wave": 4.0 if mismatch else 1.0})
            care.append(case.get("maintenance", []))
    rec = plant.simulate(machines, plans)
    phi = L.features(rec)
    shape = (len(names), MACHINES)
    half0, half1 = L.FROZEN.base.margin, L.ClosureSettings(**config).margin
    methods = {}

    def add(name, stat, ref, snaps, verdict=None):
        methods[name] = dict(stat=stat, ref=ref[..., 2:4], snaps=snaps, verdict=verdict)

    def plain(result, margin, base=None):
        space = FaultSpace(FAULTS, margin, L.FROZEN.base.design)

        def verdict(row, k):
            shift = 0 if base is None else base[row, k]
            d = diagnose(result.mean[row, k].astype(float) - shift, result.cov[row, k].astype(float), space, 4.0)
            return d.status, [frozenset(q) for q in d.candidates]
        return verdict

    def snapshots(result):
        x = result.snap_x
        return np.concatenate([x[..., L.O0:L.O0 + 7], x[..., L.W0:]], -1)

    frozen = L.run(rec, model, L.FROZEN, keep=KEEP, maintenance=care)
    add("frozen", L.statistic(frozen.mean, frozen.cov, half0), frozen.ref, snapshots(frozen), plain(frozen, half0))
    add("frozen_tight", L.statistic(frozen.mean, frozen.cov, half1), frozen.ref, snapshots(frozen), plain(frozen, half1))
    raw = L.run(rec, model, L.FROZEN, keep=KEEP)
    trained = L.run(crec, model, L.FROZEN, keep=KEEP)
    cphi = L.features(crec)
    for name, options in BL.CONVENTIONAL.items():
        start = None
        if options["mode"] == 2:  # same commissioning data as the proposed learner
            _, _, snap = BL.follow(trained, cphi, half0, session=2400, **{**options, "gate": False})
            W0, cov0 = snap[:, -1, 7:], np.diag(np.square([0.35] * 10 + [0.03] * 2))
            info = np.linalg.inv(cov0) + 0 * cov0
            cov = []
            for m in range(MACHINES):
                J = info.copy()
                for a, (c, f) in enumerate(L.MAP):
                    for b, (c2, f2) in enumerate(L.MAP):
                        if c == c2:
                            J[a, b] += np.mean(cphi[m, :, f] * cphi[m, :, f2]) * 480 / (600 * [1e-4, 2.5e-5, 2.5e-3, 2.5e-3][c] * 2)
                cov.append(np.linalg.inv(J))
            start = W0[rec.machine], np.stack(cov)[rec.machine]
        margin = half1 if name.endswith("tight") else half0
        stat, ref, snap = BL.follow(raw, phi, margin, resets=care, start=start, **options)
        add(name, stat, ref, snap, plain(raw, margin, ref))
    drift = L.Settings(map=(), map_sd=(), offset_walk=L.FROZEN.base.walk_ratio / 2)
    adaptive = L.run(rec, model, drift, keep=KEEP, maintenance=care)
    add("adaptive_kalman", L.statistic(adaptive.mean, adaptive.cov, half0), adaptive.ref, snapshots(adaptive),
        plain(adaptive, half0))
    monitor = L.ClosureMonitor(L.ClosureSettings(**config)).commission(crec, model)
    stat = monitor.score(rec, keep=KEEP, maintenance=care)
    r = monitor.results[0]
    add("closure", stat, r.ref, snapshots(r), monitor.verdict)
    sd = np.sqrt(r.refvar).reshape(shape + (-1, 2))
    for tag, change in ABLATIONS.items():
        other = L.ClosureMonitor(L.ClosureSettings(**(config | change))).commission(crec, model)
        score, r = other.score(rec, keep=KEEP, maintenance=care), other.results[0]
        add(f"ablate_{tag}", score, r.ref, snapshots(r), other.verdict)
    blind = L.ClosureMonitor(L.ClosureSettings(**config)).commission(crec, model)
    add("closure_no_report", blind.score(rec, keep=KEEP), blind.results[0].ref, snapshots(blind.results[0]), blind.verdict)

    truth = true_displacement(rec, model)[:, ::KEEP].reshape(shape + (-1, 2))
    fault = rec.fault.transpose(0, 2, 1)[:, ::KEEP].reshape(shape + (-1, 7))
    running = (~(rec.idle | rec.zero))[:, ::KEEP].reshape(shape + (-1,))
    n = S // KEEP
    sessions = FULL // S
    mean_phi = np.stack([(phi[:, ::KEEP] * running.reshape(-1, running.shape[-1])[..., None])[:, k * n:(k + 1) * n].sum(1)
                         / running.reshape(-1, running.shape[-1])[:, k * n:(k + 1) * n].sum(1)[:, None]
                         for k in range(sessions)], 1).reshape(shape + (sessions, 5))
    out = {}
    for method, q in methods.items():
        stat = q["stat"].reshape(shape + (-1,)) > 4.0
        ref, snaps = q["ref"].reshape(shape + (-1, 2)), q["snaps"].reshape(shape + (sessions, -1))
        row = out[method] = {}
        for c, name in enumerate(names):
            case, a = book[name], stat[c]
            active = np.abs(case["fault"][:, ::KEEP]).max(0) > 0
            if case.get("healthy"):
                active[:] = False
            good = ~active
            if "healthy_after" in case:
                u, v = case["healthy_after"]
                active[u // KEEP:v // KEEP] = False
                good[u // KEEP:v // KEEP] = True
                good[u // KEEP:(u + 600) // KEEP] = False  # declared recommissioning window
            res = {"alarm_by_session": a.reshape(MACHINES, sessions, n).mean(-1).tolist(),
                   "false_alarm": float(a[:, good].mean()) if good.any() else None}
            if active.any():
                res["missed"] = float((~a[:, active]).mean())
                first = np.argmax(active)
                hits = [np.flatnonzero(a[m, first:] & active[first:]) for m in range(MACHINES)]
                res["latency_s"] = [int(h[0] * KEEP) if len(h) else None for h in hits]
                causes = case.get("causes") or {FAULTS[j] for j in range(7) if abs(case["fault"][j, -1]) > 0}
                tags = []
                for m in range(MACHINES):
                    status, sets = q["verdict"](c * MACHINES + m, -1)
                    tags.append(("undetected" if status == "healthy" else "insufficient") if not sets else
                                "exact" if sets == [frozenset(causes)] else
                                "in_set" if frozenset(causes) in sets else
                                "partial" if any(set(z) & causes for z in sets) else "wrong")
                res["final"] = tags
            if "healthy_after" in case:
                u, v = (x // KEEP for x in case["healthy_after"])
                quiet = [np.flatnonzero(a[m, u:v]) for m in range(MACHINES)]
                res["recovery_s"] = [int((h[-1] + 1) * KEEP) if len(h) else 0 for h in quiet]  # last alarm after repair
                miss = np.abs(truth[c][:, u:v, 0] - ref[c][:, u:v, 0])[:, -n:]
                res["repaired_error"] = [float(miss[m][running[c][m, u:v][-n:]].mean()) for m in range(MACHINES)]
            if name == "D_symptom_vanishes":
                latched = [L.supervise(a[m], hold=60 // KEEP) for m in range(MACHINES)]
                res["gone_flagged"] = float(np.mean([(z[8 * n:11 * n] > 0).mean() for z in latched]))
                res["gone_alarm"] = float(a[:, 8 * n:11 * n].mean())
            error = truth[c] - ref[c]
            use = running[c]
            tail = np.zeros(n, bool)
            tail[n // 2:] = True
            rms = lambda x, w: np.sqrt((x**2 * w[..., None]).sum(1) / w.sum(1)[:, None])  # noqa: E731
            if method == "closure":  # how honest is the learner's own uncertainty?
                last = np.flatnonzero(use[0])[-60:]
                res["stated_sd"] = sd[c][:, last].mean((0, 1)).tolist()
                res["actual_rms"] = np.sqrt((error[:, last] ** 2).mean((0, 1))).tolist()
            if case.get("twin") is None:
                res["error"] = [rms(error[:, k * n:(k + 1) * n], use[:, k * n:(k + 1) * n] * tail).tolist()
                                for k in range(sessions)]
                res["error_on_arrival"] = [rms(error[:, k * n:k * n + n // 4], use[:, k * n:k * n + n // 4]).tolist()
                                           for k in range(sessions)]
                res["displacement"] = [rms(truth[c][:, k * n:(k + 1) * n], use[:, k * n:(k + 1) * n] * tail).tolist()
                                       for k in range(sessions)]
            else:
                twin = index[case["twin"]]
                # Same context for both twins, so only the learned knowledge differs.
                grid = mean_phi[twin]  # (machine, session as context, 5)
                bad = reference_at(snaps[c][:, :, None], grid[:, None])
                fine = reference_at(snaps[twin][:, :, None], grid[:, None])
                seen = np.tril(np.ones((sessions, sessions), bool))
                shift = np.where(seen[None, ..., None], bad - fine, np.nan)
                res["contamination"] = np.sqrt(np.nanmean(shift**2, 2)).tolist()  # (machine, after session, coord)
                res["contamination_signed"] = np.nanmean(shift, 2).tolist()
                res["fault_log"] = fault[c][:, n - 1::n, 2:4].tolist()
            row[name] = res
    print(f"seed {seed}: {time.time() - clock:.0f} s", flush=True)
    return {"seed": seed, "accepted": model["accepted"].tolist(), "methods": out}


def digest(results):
    names, methods = list(results[0]["methods"]["frozen"]), list(results[0]["methods"])
    table = {}
    for m in methods:
        get = lambda c, k: np.concatenate([np.atleast_1d(np.array(r["methods"][m][c][k], float)) for r in results])  # noqa: E731, B023
        t = table[m] = {}
        healthy = [c for c in names if c.endswith("_healthy")]
        t["healthy_false_alarm"] = float(np.mean([get(c, "false_alarm").mean() for c in healthy]))
        for c in names:
            row = t[c] = {}
            one = results[0]["methods"][m][c]
            for k in ("false_alarm", "missed"):
                if one.get(k) is not None:
                    v = get(c, k)
                    row[k], row[k + "_sd"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
            if "latency_s" in one:
                lat = [x for r in results for x in r["methods"][m][c]["latency_s"]]
                row["median_latency_s"] = float(np.median([FULL if x is None else x for x in lat]))
                row["never_detected"] = sum(x is None for x in lat)
                tags = [x for r in results for x in r["methods"][m][c]["final"]]
                row["final"] = {x: tags.count(x) for x in sorted(set(tags))}
            if "stated_sd" in one:
                row["stated_sd"] = np.mean([r["methods"][m][c]["stated_sd"] for r in results], 0).tolist()
                row["actual_rms"] = np.sqrt(np.mean([np.square(r["methods"][m][c]["actual_rms"]) for r in results], 0)).tolist()
            for k in ("recovery_s", "repaired_error", "gone_flagged", "gone_alarm"):
                if k in one:
                    row[k] = float(np.mean(get(c, k)))
            if "error" in one:
                e, a, d = (np.stack([np.array(r["methods"][m][c][k]) for r in results], 1)
                           for k in ("error", "error_on_arrival", "displacement"))  # session, seed, machine, coord
                row["error_by_session"] = np.sqrt((e**2).mean((1, 2))).tolist()
                row["arrival_by_session"] = np.sqrt((a**2).mean((1, 2))).tolist()
                row["adaptation_error"] = np.sqrt((e**2).mean((0, 1, 2))).tolist()
                # Learnable opportunities: visits displaced beyond the frozen tolerance.
                alarm = np.stack([np.array(r["methods"][m][c]["alarm_by_session"]).T for r in results], 1)
                half = np.array(L.FROZEN.base.margin)[2:4]
                chance = d > half
                done = (e <= half) & (alarm < 0.05)[..., None]
                row["safe_learning_coverage"] = float((done & chance).sum() / max(chance.sum(), 1))
                row["opportunities"] = int(chance.sum())
            if "contamination" in one:
                q, s, f = (np.concatenate([np.array(r["methods"][m][c][k]) for r in results])
                           for k in ("contamination", "contamination_signed", "fault_log"))
                row["contamination_final"] = np.sqrt((q[:, -1] ** 2).mean(0)).tolist()
                row["contamination_peak"] = float(np.sqrt((q**2).mean(0)).max())
                truth = f[:, -1].mean(0)
                j = int(np.argmax(truth))
                present = f[:, :, j].mean(0) > 0.02
                if present.any():
                    ratio = np.sqrt((q[:, :, j] ** 2).mean(0))[present] / f[:, :, j].mean(0)[present]
                    row["peak_ratio"], row["ratio_by_session"] = float(ratio.max()), ratio.tolist()
                row["assimilation_ratio"] = [float(np.sqrt((q[:, -1, j] ** 2).mean()) / truth[j]) if truth[j] > 0.01 else None
                                             for j in range(2)]
                row["assimilation_signed"] = [float(s[:, -1, j].mean() / truth[j]) if truth[j] > 0.01 else None
                                              for j in range(2)]
    return table


def redigest(path):
    """Recompute the summary of a finished run from its stored per-seed results."""
    from pathlib import Path
    data = json.loads(Path(path).read_text())
    data["summary"] = digest(data["per_seed"])
    Path(path).write_text(json.dumps(data) + "\n")
    return data["summary"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mismatch", action="store_true", help="unmodelled healthy physics, delays, extra loss")
    parser.add_argument("--config", default=str(ROOT / "configs/closure.json"))
    args = parser.parse_args()
    from pathlib import Path
    config = json.loads(Path(args.config).read_text())["closure"]
    seeds = [int(s) for s in args.seeds.split(",")]
    with Pool(min(4, len(seeds))) as pool:
        results = pool.map(run_seed, [(s, config, args.mismatch) for s in seeds], chunksize=1)
    table = digest(results)
    Path(args.output).write_text(json.dumps({"seeds": seeds, "config": config, "summary": table,
                                             "per_seed": results}, default=float) + "\n")
    for m, t in table.items():
        print(f"\n{m}: healthyFA {100 * t['healthy_false_alarm']:.2f}%  A err {np.round(t['A_healthy']['adaptation_error'], 3)}"
              f" SLC {t['A_healthy']['safe_learning_coverage']:.2f}  E err {np.round(t['E_healthy']['adaptation_error'], 3)}"
              f" SLC {t['E_healthy']['safe_learning_coverage']:.2f}")
        for c, r in t.items():
            if isinstance(r, dict) and "missed" in r:
                print(f"  {c:28s} FA {100 * (r.get('false_alarm') or 0):5.1f} miss {100 * r['missed']:5.1f} "
                      f"lat {r['median_latency_s']:6.0f} FAR {[None if x is None else round(x, 3) for x in r['assimilation_ratio']]}"
                      f" cont {np.round(r['contamination_final'], 3)} {r['final']}")


if __name__ == "__main__":
    main()
