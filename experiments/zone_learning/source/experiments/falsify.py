"""Experiments designed to break zone learning. Each attacks one assumption.

audit       do certified healthy intervals contain the healthy value? (faulted run against its fault-free twin)
bounds      what happens when the stated error bound is wrong by a factor
slope       healthy temperature dependence steeper than the stated bound
drift       a healthy level that wanders without any context reason
returns     how performance depends on how often a known context is revisited
hidden      a fault that starts together with a context never seen before, for growing distance to known contexts
situations  can the monitor name its own situation? (the seven cases of the brief)
"""
import argparse
from multiprocessing import Pool

from bench import *
from closure import plant
from lifetime import A, FULL, S, cases, fault_array, tour


CONTEXTS = plant.CONTEXTS


def life(seed, names=None, plans=None, config=None, change=None, monitor=None, count=5):
    machines, crec, model = common.fleet(seed)
    if change:
        machines = {k: v.copy() for k, v in machines.items()}
        change(machines)
    rec = plant.simulate(machines, plans)
    m = monitor or Z.ZoneMonitor(Z.settings_from(config or config_file()["zone"])).commission(crec, model)
    return rec, m, m.score(rec) > 4


def plan(seed, machine, sessions, fault, **k):
    return {"machine": machine, "seed": [seed, 9, machine], "sessions": tour(sessions), "fault": fault, **k}


def audit(seed):
    """Certified interval against the healthy value seen by the fault-free twin at the same instant."""
    book, out = cases(), {}
    names = ["B_friction", "B_cooling", "F_stay_fault", "F_step_on_arrival", "F_fast_wear_on_arrival", "D_symptom_vanishes",
             "F_cold_locked_first"]
    for name in names:
        fault = book[name]["fault"]
        plans = [plan(seed, m, book[name]["tour"], f) for f in (fault, np.zeros_like(fault)) for m in range(5)]
        rec, mon, _ = life(seed, plans=plans)
        c = 4 if name == "B_cooling" else 2
        a, b = mon.healthy[:5, :, c], mon.healthy[5:, :, c]
        # Two correct intervals about the same healthy value must overlap. Disjoint ones prove a false certificate.
        gap = np.maximum(a[..., 0], b[..., 0]) - np.minimum(a[..., 1], b[..., 1])
        out[name] = {"disjoint_time": float((gap > 0).mean()), "machines_with_any": int((gap > 0).any(1).sum()),
                     "worst_gap": float(gap.max()), "median_width": float(np.median(a[..., 1] - a[..., 0])),
                     "proven_minus_true_worst": float((mon.proven[:5, :, c, 0] - np.maximum(rec.fault[:5, 3 if c == 4 else 2, ::5], 0)).max())}
    return out


def bounds(seed):
    book, out, base = cases(), {}, config_file()["zone"]
    names = ["A_healthy", "E_healthy", "B_friction", "B_cooling"]
    for factor in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        z = json.loads(json.dumps(base))
        z["friction"]["eps"] *= factor
        z["friction"]["aid"] *= factor
        z["cooling"]["eps"] *= factor
        z["windows"] = [[w, e * factor, a * factor] for w, e, a in z["windows"]]
        plans = [plan(seed, m, book[n]["tour"], book[n]["fault"]) for n in names for m in range(5)]
        _, mon, _ = life(seed, plans=plans, config=z)
        alarm = (mon.ratio > 1).any(-1)
        out[str(factor)] = {"false_alarm_friction": float(alarm[:10, :, 2].mean()), "false_alarm_cooling": float(alarm[:10, :, 4].mean()),
                            "missed_friction": float(1 - alarm[10:15, S // 2 // 5:, 2].mean()),
                            "missed_cooling": float(1 - alarm[15:20, S // 2 // 5:, 4].mean())}
    return out


def slope(seed):
    out = {}
    fault = fault_array(FULL)
    for factor in (1.0, 1.5, 2.0, 3.0, 4.0):
        def change(m, factor=factor):
            m["kT"] = m["kT"] * factor
        plans = [plan(seed, m, A, fault) for m in range(5)]
        # The machine is commissioned as it was; its real temperature dependence is stronger.
        _, mon, alarm = life(seed, plans=plans, change=change)
        out[str(factor)] = {"false_alarm": float(alarm.mean()), "friction": float((mon.ratio > 1).any(-1)[..., 2].mean())}
    return out


def drift(seed):
    """Healthy friction level follows a random walk between sessions, up and down, for no visible reason."""
    out = {}
    for size in (0.0, 0.02, 0.04, 0.08):
        for retain in (0.0, 0.002):
            plans = []
            for m in range(5):
                steps = np.cumsum(np.random.default_rng([seed, 77, m]).normal(0, size, 14))
                fault = np.zeros((7, FULL))
                fault[2] = np.expm1(np.repeat(steps, S))
                plans.append(plan(seed, m, A, fault))
            _, mon, alarm = life(seed, plans=plans, config=config_file()["zone"] | {"retain": retain})
            out[f"walk {size} per session, leak {retain}"] = {
                "false_alarm": float(alarm.mean()), "contradictions": float((mon.code[..., 2] > 0).mean())}
    return out


def returns(seed):
    """The same slow wear. The machine sees base only every n-th session; the others are cold or enclosed."""
    out = {}
    for every in (2, 4, 7, 14):
        names = " ".join("base" if k % every == 0 else ("cold", "enclosed", "heavy")[k % 3] for k in range(14))
        for tag, fault in (("healthy", fault_array(FULL)), ("wear", fault_array(FULL, ("friction", 0.6, S // 2, FULL - S)))):
            _, mon, alarm = life(seed, plans=[plan(seed, m, names, fault) for m in range(5)])
            row = out.setdefault(str(every), {})
            if tag == "healthy":
                row["false_alarm"] = float(alarm.mean())
                row["width"] = float(np.median(mon.healthy[..., 2, 1] - mon.healthy[..., 2, 0]))
            else:
                row["missed"] = float(1 - alarm[:, S // 2 // 5:].mean())
                row["final_detected"] = float(alarm[:, -1].mean())
    return out


def hidden(seed):
    """Wear of 0.30 log that starts while conditions move to an unseen ambient temperature, which the machine never leaves.

    running   the machine keeps running, so its housing passes through every temperature on the way
    stopped   no data for two sessions while the change and the wear happen: the case of Theorem 6
    """
    out = {}
    for ambient in (24, 14, 4, -6, -16, -26):
        contexts = CONTEXTS | {"new": (float(ambient), 0.0, (0.02, 0.10), (12.0, 24.0))}
        for mode in ("running", "stopped"):
            loss = np.zeros(FULL)
            loss[S:3 * S] = 1.0 * (mode == "stopped")
            for tag, size in (("healthy", 0.0), ("wear", 0.35)):
                fault = fault_array(FULL, ("friction", size, S, 0))
                plans = [plan(seed, m, "base " + "new " * 13, fault, contexts=contexts, loss=loss) for m in range(5)]
                for bound in (0.006, 0.02):
                    z = json.loads(json.dumps(config_file()["zone"]))
                    z["friction"]["lipschitz"] = bound
                    _, mon, _ = life(seed, plans=plans, config=z)
                    alarm = (mon.ratio[:, :, 2] > 1).any(-1)
                    out.setdefault(f"{mode}, slope bound {bound}", {}).setdefault(str(24 - ambient), {})[tag] = float(alarm[:, 3 * S // 5:].mean())
    return out


def situations(seed):
    """Agreement between the monitor's own description and the truth, on the friction channel."""
    book = cases()
    out = {}

    def run(name, **k):
        _, mon, alarm = life(seed, plans=[plan(seed, m, book[name]["tour"], book[name]["fault"], **k) for m in range(5)])
        return mon, alarm

    mon, alarm = run("A_healthy")
    say = mon.situation()
    n = S // 5
    late = slice(n // 2, n)
    names = A.split()
    first = [k for k, c in enumerate(names) if c not in names[:k] and c != "base"]
    again = [k for k, c in enumerate(names) if c in names[:k]]
    pick = lambda sessions: np.concatenate([say[:, k * n:(k + 1) * n][:, :n // 2] for k in sessions], 1)  # noqa: E731
    out["1 healthy change is not called a fault"] = float(np.mean(~np.isin(say, ["gradual fault", "abrupt fault"])))
    out["4 known context recognised on return"] = float(np.mean(pick(again) == "known context"))
    new = ["unseen context", "provisional context"]
    out["5 first visit called unseen or provisional"] = float(np.mean(np.isin(pick(first), new)))
    cold = [k for k in first if names[k] == "cold"]  # the only named context far outside the commissioned temperatures
    out["5b first cold visit called unseen or provisional"] = float(np.mean(np.isin(pick(cold), new))) if cold else None
    for tag, name, word in (("2 slow wear called gradual", "B_friction", "gradual fault"),
                            ("3 sudden wear called abrupt", "F_step_on_arrival", "abrupt fault")):
        mon, alarm = run(name)
        say = mon.situation()
        found = np.isin(say, ["gradual fault", "abrupt fault"])
        out[tag] = float(np.mean(say[found] == word)) if found.any() else None
    burst = np.zeros(FULL)
    burst[4 * S:6 * S] = 0.9
    mon, _ = run("A_healthy", loss=burst)
    say = mon.situation()
    out["6 heavy data loss called unreliable"] = float(np.mean(say[:, int(4.5 * n):6 * n] == "unreliable observation"))
    mon, alarm = run("B_cooling")
    ok = [len(mon.verdict(m, -1)[1]) > 1 for m in range(5) if alarm[m, -1]]
    out["7 cooling or sensor reported as undecided"] = float(np.mean(ok)) if ok else None
    return out


STUDIES = {f.__name__: f for f in (audit, bounds, slope, drift, returns, hidden, situations)}


def average(rows):
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    good = [r for r in rows if r is not None]
    return float(np.mean(good)) if good else None


def one(job):
    name, seed = job
    return STUDIES[name](seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--studies", default=",".join(STUDIES))
    p.add_argument("--seeds", required=True)
    p.add_argument("--output")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    seeds, picked = [int(s) for s in a.seeds.split(",")], a.studies.split(",")
    jobs = [(n, s) for n in picked for s in seeds]
    with Pool(a.jobs) as pool:
        got = pool.map(one, jobs, chunksize=1)
    result = {n: {"mean": average([g for g, j in zip(got, jobs, strict=True) if j[0] == n]),
                  "per_seed": {str(j[1]): g for g, j in zip(got, jobs, strict=True) if j[0] == n}} for n in picked}
    for n in picked:
        print(n)
        for k, v in result[n]["mean"].items():
            print("  ", k, v if not isinstance(v, dict) else {q: (round(x, 4) if isinstance(x, float) else x) for q, x in v.items()})
    if a.output:
        Path(a.output).write_text(json.dumps({"seeds": seeds, "studies": result}) + "\n")
