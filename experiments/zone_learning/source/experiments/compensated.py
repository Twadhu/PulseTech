"""Do zones beat rivals that do not learn? Friction channel only.

fixed     subtract the temperature slope measured at commissioning, alarm above a limit
robust    the same, but the limit also allows for the slope bound and reading errors zones assume: same assumptions, no memory
zones     the frozen method

The healthy friction law is then made to differ from what commissioning saw, by scaling the true temperature exponent.
Added after the held-out runs had been read, so it is not part of the pre-stated comparison. No setting was tuned on seeds
other than 101-103; "fixed 0.13" uses the specified healthy margin itself, "robust" is given by the assumptions.
"""
import argparse
from multiprocessing import Pool

from bench import *
from closure import plant
from lifetime import cases, tour

NAMES = ("A_healthy", "E_healthy", "F_stay_healthy", "B_friction", "F_stay_fault", "F_step_on_arrival", "F_fast_wear_on_arrival",
         "F_cold_locked_first")
FACTORS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)


def rivals():
    z = config_file()["zone"]
    chart = lambda limit, allowance=0.0: z | {"charts": z["charts"] + [[2, 1.0, limit]], "compensate": True, "allowance": allowance}  # noqa: E731
    ch = z["friction"]
    return {"fixed 0.13": chart(0.13), "fixed 0.25": chart(0.25),
            "robust": chart(ch["margin"] + 2 * (ch["eps"] + 0.005), ch["lipschitz"]), "zones": z}


def run(job):
    seed, factor = job
    machines, crec, model = common.fleet(seed, mismatch=factor == "mismatch")
    if factor != "mismatch":  # "mismatch" is the benchmark's own unmodelled physics
        machines = {k: v.copy() for k, v in machines.items()}
        machines["kT"] = machines["kT"] * factor
    book, out = cases(), {}
    rec = plant.simulate(machines, [{"machine": m, "seed": [seed, 9, m], "sessions": tour(book[n]["tour"]), "fault": book[n]["fault"],
                                     **({"loss": 0.05, "delayed": True, "ambient_wave": 4.0} if factor == "mismatch" else {})}
                                    for n in NAMES for m in range(5)])
    for tag, z in rivals().items():
        mon = Z.ZoneMonitor(Z.settings_from(z)).commission(crec, model)
        mon.score(rec)
        alarm = (mon.ratio[:, :, 2] > 1).any(-1)
        active = rec.fault[:, 2, ::5][:, : alarm.shape[1]] > 0.13  # wear truly above the healthy margin
        out[tag] = {}
        for k, n in enumerate(NAMES):
            a, f = alarm[5 * k:5 * k + 5], active[5 * k:5 * k + 5]
            out[tag][n] = float(a.mean()) if "healthy" in n else float(1 - a[f].mean())
        out[tag]["healthy_false_alarm"] = float(np.mean([out[tag][n] for n in NAMES[:3]]))
        out[tag]["machines_with_false_alarm"] = float(alarm[:15].reshape(3, 5, -1).any((0, 2)).mean())
        out[tag]["pre_onset_or_healthy_max_ratio"] = float(mon.ratio[:15, :, 2].max())
    return factor, out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True)
    p.add_argument("--output")
    p.add_argument("--mismatch", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    factors = ("mismatch",) if a.mismatch else FACTORS
    with Pool(a.jobs) as pool:
        got = pool.map(run, [(s, f) for s in seeds for f in factors], chunksize=1)
    result = {str(f): {t: {k: float(np.mean([o[t][k] for g, o in got if g == f])) for k in got[0][1][t]} for t in rivals()} for f in factors}
    for f, r in result.items():
        for t, v in r.items():
            print(f, f"{t:11s}", {k[:18]: round(100 * x, 1) for k, x in v.items()})
    if a.output:
        Path(a.output).write_text(json.dumps({"seeds": seeds, "added_after_heldout": True, "result": result}) + "\n")
