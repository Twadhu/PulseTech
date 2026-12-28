"""Exact local identifiability per experiment set (Taylor coefficients of the outputs, arithmetic modulo a prime).

The rank condition is generic and local. It says nothing about noise (practical identifiability) or about a
second distant solution (global identifiability, see symbolic.py check 7).

    python verify/exact_rank.py
"""
import json
import random
from pathlib import Path

P = (1 << 61) - 1
random.seed(4)
ORDER = 14
NAMES = ["R", "K", "J", "b", "tc", "Gwh", "Gha", "Ch", "Cw", "o_i", "g_i", "g_w", "b_T", "env", "load0", "load1", "J_load"]
NOMINAL = {n: random.randrange(2, P) for n in NAMES}
inv = lambda x: pow(x % P, P - 2, P)


def mul(a, b, k):
    return sum(a[j] * b[k - j] for j in range(k + 1)) % P


def outputs(p, x0, kind, volts, arbitrary):
    """Taylor coefficients of the measured signals. ``arbitrary`` holds free load coefficients or None."""
    L, alpha, eta, kb = 17, 23, 31, 37
    coupled = kind.endswith("+load")
    J = p["J"] + (p["J_load"] if coupled else 0)
    i, w, tw, th = ([x0[n]] for n in ("i", "w", "Tw", "Th"))
    amb = p["env"]
    if kind == "stall":
        w[0] = 0
    for k in range(ORDER):
        one = lambda c: c if k == 0 else 0
        res = [(p["R"] * ((1 if m == 0 else 0) + alpha * tw[m])) % P for m in range(k + 1)]
        ke = [(p["K"] * ((1 if m == 0 else 0) - kb * th[m])) % P for m in range(k + 1)]
        ri, kw, ki = mul(res, i, k), mul(ke, w, k), mul(ke, i, k)
        ii = [mul(i, i, m) for m in range(k + 1)]
        ww = mul(w, w, k)
        d = inv(k + 1)
        if coupled:
            load = arbitrary[k] if arbitrary else (one(p["load0"]) + p["load1"] * w[k])
        else:
            load = 0
        if kind.startswith("coast"):
            i[0] = 0
            i.append(0)
            ki = 0
        else:
            i.append((volts[k] - ri - kw) * inv(L) * d % P)
        w.append(0 if kind == "stall" else (ki - p["b"] * w[k] - one(p["tc"]) - load) * inv(J) * d % P)
        copper = mul(res, ii, k) if not kind.startswith("coast") else 0
        flow = p["Gwh"] * (tw[k] - th[k])
        tw.append((copper - flow) * inv(p["Cw"]) * d % P)
        fric = p["b"] * ww + p["tc"] * w[k]
        th.append((flow + eta * fric - p["Gha"] * (th[k] - one(amb))) * inv(p["Ch"]) * d % P)
    y = {"i": [(p["g_i"] * a) % P for a in i], "w": [(p["g_w"] * a) % P for a in w], "Th": th[:]}
    y["i"][0] += p["o_i"]
    y["Th"][0] += p["b_T"]
    if kind.startswith("coast"):
        y["V"] = [mul([(p["K"] * ((1 if m == 0 else 0) - kb * th[m])) % P for m in range(k + 1)], w, k) for k in range(ORDER)]
        del y["i"]
    return [v % P for key in y for v in y[key][:ORDER]]


def rank(rows, cols):
    rows, r = [q[:] for q in rows], 0
    for c in range(cols):
        k = next((k for k in range(r, len(rows)) if rows[k][c]), None)
        if k is None:
            continue
        rows[r], rows[k] = rows[k], rows[r]
        f = inv(rows[r][c])
        rows[r] = [x * f % P for x in rows[r]]
        for k in range(len(rows)):
            if k != r and rows[k][c]:
                g = rows[k][c]
                rows[k] = [(x - g * y) % P for x, y in zip(rows[k], rows[r])]
        r += 1
    return r


def jacobian(experiments, free, arbitrary_load):
    """Exact derivatives: run the recursion modulo P**2 at p + P*e. The coefficient of P is the derivative."""
    global P
    prime, square = P, P * P
    rows = []
    for number, (kind, tools) in enumerate(experiments):
        rnd = random.Random(100 + number)
        x0 = {n: rnd.randrange(2, prime) for n in ("i", "w", "Tw", "Th")}
        volts = [rnd.randrange(2, prime) for _ in range(ORDER)]
        loads = [rnd.randrange(2, prime) for _ in range(ORDER)]
        local = [(e, n) for e in range(len(experiments)) for n in ("i", "w", "Tw", "Th", *([f"q{k}" for k in range(ORDER)] if arbitrary_load else []))]
        columns = []
        P = square
        globals()["inv"] = lambda x: pow(x % square, -1, square)

        def run(p, x, q):
            y = outputs(p, x, kind, volts, q if arbitrary_load else None)
            if tools == "tach":
                y = y + [x["w"] % square]
            if tools == "clamp":
                y = y + [x["i"] % square]
            if tools == "thermometer":
                y = y + [x["Th"] % square]
            if tools == "air probe":
                y = y + [p["env"] % square]
            return y

        origin = run(NOMINAL, x0, loads)
        for n in free:
            p = dict(NOMINAL)
            p[n] += prime
            columns.append([((a - b) % square) // prime for a, b in zip(run(p, x0, loads), origin)])
        for e, n in local:
            if e != number:
                columns.append([0] * len(origin))
                continue
            x, q = dict(x0), list(loads)
            if n[0] == "q":
                q[int(n[1:])] += prime
            else:
                x[n] += prime
            columns.append([((a - b) % square) // prime for a, b in zip(run(NOMINAL, x, q), origin)])
        P = prime
        globals()["inv"] = lambda x: pow(x % prime, prime - 2, prime)
        rows += [list(r) for r in zip(*columns)]
    return rows


def identifiable(experiments, free, arbitrary_load=False):
    rows = jacobian(experiments, free, arbitrary_load)
    total = len(rows[0])
    full = rank(rows, total)
    out = {}
    for c, n in enumerate(free):
        reduced = [r[:c] + r[c + 1:] for r in rows]
        out[n] = rank(reduced, total - 1) == full - 1
    return out


SETS = {
    "loaded running": [("run+load", "")],
    "loaded running + loaded coast": [("run+load", ""), ("coast+load", "")],
    "idle running": [("run", "")],
    "idle coast": [("coast", "")],
    "idle running + idle coast": [("run", ""), ("coast", "")],
    "idle running + idle coast + tachometer": [("run", "tach"), ("coast", "")],
    "idle running + idle coast + tachometer + clamp": [("run", "tach"), ("coast", ""), ("run", "clamp")],
    "loaded running + tachometer": [("run+load", "tach")],
}
QUESTIONS = {
    "magnet vs encoder, J anchored": ["K", "g_w", "tc", "b"],
    "magnet vs encoder, J free": ["K", "g_w", "tc", "b", "J"],
    "all physical, sensors trusted": ["R", "K", "J", "b", "tc", "Gwh", "Gha", "Ch"],
    "all physical + current and speed gains": ["R", "K", "J", "b", "tc", "Gwh", "Gha", "Ch", "g_i", "g_w"],
}

if __name__ == "__main__":
    report = {}
    for name, experiments in SETS.items():
        for load in ((False, True) if any("load" in k for k, _ in experiments) else (False,)):
            label = name + (" (arbitrary load)" if load else "")
            report[label] = {}
            for q, free in QUESTIONS.items():
                extra = [] if load or not any("load" in k for k, _ in experiments) else ["load0", "load1"]
                extra += ["J_load"] if any("load" in k for k, _ in experiments) else []
                got = identifiable(experiments, free + extra, load)
                report[label][q] = [n for n in free if not got[n]]
            print(label)
            for q, bad in report[label].items():
                print(f"    {q:36s} not identifiable: {', '.join(bad) or 'none'}")
    Path(__file__).resolve().parents[1].joinpath("results/exact_rank.json").write_text(json.dumps(report, indent=1))
