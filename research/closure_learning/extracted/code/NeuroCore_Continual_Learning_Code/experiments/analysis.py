"""Resources, number format and detection limits. Host timing is not a hardware measurement."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import *
from lifetime import FULL, S, cases, true_displacement

from closure.frozen import motor_plant


def resources():
    """Counted from the filter equations: dense symmetric covariance, one update per second."""
    rows = {}
    for name, n, members in (("frozen anchored monitor", 11, 1), ("closure learning", 30, 2)):
        state = n + n * (n + 1) // 2
        predict = 4 * n * n  # two covariance-vector products
        update = 2 * n * n + n * (n + 1) + 5 * n  # product, symmetric rank-1 downdate, gain and state
        judge = 2 * 7**3 + 40 * 7 * 14 + 100  # inverse plus the capped coordinate sweeps
        temporary = 6 * n + 3 * 49
        rows[name] = {
            "states": n, "members": members, "persistent_values": members * (state + 10),
            "persistent_bytes_32bit": 4 * members * (state + 10), "temporary_bytes_32bit": 4 * temporary,
            "arithmetic_per_second_learning_and_inference": members * (predict + 3 * update),
            "arithmetic_per_judgement_worst": members * judge,
            "arithmetic_worst_second_with_diagnosis": members * (predict + 3 * update + 29 * judge),
            "memory_growth_per_new_context": 0,
        }
    return rows


def precision(seed, config):
    machines, crec, model = fleet(seed)
    book = cases()
    names = ["A_healthy", "B_friction", "B_cooling", "F_stay_fault"]
    rec = plant.simulate(machines, [{"machine": m, "seed": [seed, 9, m], "sessions": tour(book[n]["tour"]),
                                     "fault": book[n]["fault"]} for n in names for m in range(MACHINES)])
    monitor = L.ClosureMonitor(L.ClosureSettings(**config)).commission(crec, model)
    a = monitor.score(rec) > 4
    ref = monitor.results[0].ref.copy()
    start = time.perf_counter()
    b = monitor.score(rec, dtype=np.float32) > 4
    elapsed = time.perf_counter() - start
    low = min(np.linalg.eigvalsh(P).min() for r in monitor.results for P in r.snap_P[:, -1])
    return {"seed": seed, "samples": int(a.size), "alarm_disagreement": float((a != b).mean()),
            "max_reference_difference": float(np.abs(ref - monitor.results[0].ref)[..., 2:4].max()),
            "smallest_covariance_eigenvalue_float32": float(low),
            "host_microseconds_per_second_of_data": 1e6 * elapsed / (len(rec.machine) * FULL),
            "note": "State and covariance stored in 32-bit floats, scalar intermediates in 64-bit. "
                    "This is a simulated storage format, not an integer or fixed-point implementation."}


def status_check(seed, config):
    """Does the learning status warn while part of a fault may still sit in the healthy reference?"""
    machines, crec, model = fleet(seed)
    book = cases()
    names = ["A_healthy", "B_friction", "F_step_on_arrival", "F_stay_fault"]
    rec = plant.simulate(machines, [{"machine": m, "seed": [seed, 9, m], "sessions": tour(book[n]["tour"]),
                                     "fault": book[n]["fault"]} for n in names for m in range(MACHINES)])
    monitor = L.ClosureMonitor(L.ClosureSettings(**config)).commission(crec, model)
    monitor.score(rec)
    slow = monitor.results[0]
    phi = L.features(rec)[:, ::KEEP]
    prior = np.sqrt(np.sum((phi * 0.35) ** 2, -1))
    judged = {"": L.learning_status(np.sqrt(monitor.results[-1].refvar[..., 0]), prior, config["margin"][2]),
              " (rejected: slow member's sd)": L.learning_status(np.sqrt(slow.refvar[..., 0]), prior, config["margin"][2])}
    truth = true_displacement(rec, model)[:, ::KEEP, 0] - rec.fault[:, 2, ::KEEP]
    error = np.abs(truth - slow.ref[..., 2])
    use = (~(rec.idle | rec.zero))[:, ::KEEP]
    out = {}
    for tag, status in judged.items():
        for c, name in enumerate(names):
            part = slice(c * MACHINES, (c + 1) * MACHINES)
            row = out[name + tag] = {}
            for kind in ("unknown", "provisional", "consolidated"):
                pick = use[part] & (status[part] == kind)
                row[kind] = {"share_of_time": float(pick.sum() / use[part].sum()),
                             "within_tolerance": float((error[part][pick] < config["margin"][2]).mean()) if pick.any() else None}
    return out


def limits(config):
    """Share of labelled fault time in which the true fault is still inside the healthy tolerance."""
    out = {}
    design = {"resistance_gradual": (0, 0.40), "friction_gradual": (2, 1.20), "current_drift": (4, 0.40),
              "temperature_drift": (6, 10.0)}
    exposure = 1200 * (1 - 0.425)
    for name, (j, size) in design.items():
        row = {}
        for tag, margin in (("frozen", L.FROZEN.base.margin), ("closure", config["margin"])):
            reach = np.expm1(margin[j]) if not plant.ADDITIVE[j] else margin[j]
            row[tag] = float(400 * reach / size / exposure)
        out["episode_" + name] = row
    for name, (j, size) in {"B_friction": (2, 0.6), "B_cooling": (3, 0.6), "B_resistance": (0, 0.25)}.items():
        out["lifetime_" + name] = {tag: float(np.expm1(margin[j]) / size * (FULL - S) / (FULL - S / 2)) for tag, margin in
                                   (("frozen", L.FROZEN.base.margin), ("closure", config["margin"]))}
    assert set(design) <= set(motor_plant.SCENARIOS)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=60011)
    parser.add_argument("--output", default=str(ROOT / "results/analysis.json"))
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/closure.json").read_text())["closure"]
    out = {"resources": resources(), "precision": precision(args.seed, config), "tolerance_limited_miss": limits(config),
           "learning_status": status_check(args.seed, config)}
    Path(args.output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
