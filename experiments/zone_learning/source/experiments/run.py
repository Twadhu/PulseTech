"""run.py {lifetime|mismatch|episodes} --seeds ... --output ... [--variants main|all]"""
import argparse
from multiprocessing import Pool

from bench import *


def variants(which):
    zone = config_file()["zone"]
    chart = json.loads((HERE / "configs/classic.json").read_text())["chosen"]
    out = {"zone": ("zone", zone)} | {k: (k, v) for k, v in chart.items()}
    if which == "all":
        loose = json.loads(json.dumps(zone))
        loose["friction"].update(lipschitz=0.02, slope_prior=0.0)
        out |= {
            "zone_everywhere": ("zone", zone | {"charts": []}),
            "zone_nominal_reference": ("zone", zone | {"certified": False}),
            "zone_one_phase": ("zone", zone | {"two_phase": False}),
            "zone_no_commissioned_slope": ("zone", loose),
            "zone_short_window_only": ("zone", zone | {"windows": zone["windows"][:1]}),
            "zone_no_context": ("zone", zone | {c: zone[c] | {"cells": 1, "radius": 1e9, "lipschitz": 0.0, "slope_prior": 0.0}
                                                for c in ("friction", "cooling")}),
            "zone_frozen_margins": ("zone", zone | {c: zone[c] | {"margin": m} for c, m in
                                                    (("offset", 0.04), ("emf", 0.015), ("friction", 0.19), ("resistance", 0.045),
                                                     ("cooling", 0.11))}),
        }
    return out


def setup(table):
    install(table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["lifetime", "mismatch", "episodes"])
    p.add_argument("--seeds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--variants", default="main")
    a = p.parse_args()
    table, seeds = variants(a.variants), [int(s) for s in a.seeds.split(",")]
    closure = json.loads((BENCH / "configs/closure.json").read_text())["closure"]
    module = episodes if a.study == "episodes" else lifetime
    flag = True if a.study == "episodes" else a.study == "mismatch"
    with Pool(min(4, len(seeds)), setup, (table,)) as pool:
        results = pool.map(module.run_seed, [(s, closure, flag) for s in seeds], chunksize=1)
    install(table)
    summary = module.summarise(results) if a.study == "episodes" else module.digest(results)
    Path(a.output).write_text(json.dumps({"study": a.study, "seeds": seeds, "zone_config": config_file(), "variants": list(table),
                                          "summary": summary, "per_seed": results}, default=float) + "\n")
    show(summary, a.study)


def show(summary, study):
    for m, t in summary.items():
        if study == "episodes":
            print(f"{m:34s} FA {100 * t['false_alarm']:.2f}/{100 * t['pre_onset_false_alarm']:.2f} miss {100 * t['missed']:.1f}",
                  list(t["verdicts"].values()), "undetected", t["events_undetected"],
                  *(f"{s[:12]} {100 * q['missed']:.0f}%/{q['median_latency_s']:.0f}s" for s, q in t["scenarios"].items()
                    if s in ("resistance_gradual", "friction_gradual", "current_drift", "temperature_drift", "cooling_abrupt")))
        else:
            a = t["A_healthy"]
            print(f"{m:34s} FA {100 * t['healthy_false_alarm']:.2f}% err {np.round(a['adaptation_error'], 3)} | miss",
                  *(f"{c[2:9]} {100 * t[c]['missed']:.0f}" for c in t if isinstance(t[c], dict) and "missed" in t[c]),
                  "| assim", [None if x is None else round(x, 3) for x in t["B_friction"]["assimilation_ratio"]],
                  [None if x is None else round(x, 3) for x in t["B_cooling"]["assimilation_ratio"]])


if __name__ == "__main__":
    main()
