"""Exact structural identifiability of the extended DC motor model.

    L i'   = V - R(1 + a(Tw - T0)) i - Ke w
    J w'   = Kt i - B w - Tc - load(t)
    Cw Tw' = R(1 + a(Tw - T0)) i^2 - (Tw - Th)/Rwh
    Ch Th' = (Tw - Th)/Rwh + eta (B w + Tc) w - G (Th - Tamb)

A parameter vector is locally identifiable iff the Taylor coefficients of the outputs
have an injective derivative with respect to it (observability rank condition). The
coefficients are propagated as truncated power series with first-order dual parts over
the prime field 2^61-1 at random points, so ranks are exact with probability ~1 and no
floating tolerance is involved. (Sedoglavic's probabilistic test, specialised.)

An *arbitrary* load is represented by making every one of its Taylor coefficients an
unknown, which is the algebraic form of an unknown input.
"""

from __future__ import annotations

import random

P = (1 << 61) - 1
FAULTS = ("R", "Ke", "Tc", "B", "G", "b_i", "s_w", "b_T")


class Dual:
    """Value plus gradient, modulo P."""

    __slots__ = ("g", "v")

    def __init__(self, v, g):
        self.v, self.g = v % P, g

    def __add__(self, o):
        return Dual(self.v + o.v, [(a + b) % P for a, b in zip(self.g, o.g)])

    def __sub__(self, o):
        return Dual(self.v - o.v, [(a - b) % P for a, b in zip(self.g, o.g)])

    def __mul__(self, o):
        return Dual(self.v * o.v, [(self.v * b + o.v * a) % P for a, b in zip(self.g, o.g)])


def rank_and_nullspace(rows, columns):
    rows = [r[:] for r in rows]
    pivots, r = [], 0
    for c in range(columns):
        k = next((k for k in range(r, len(rows)) if rows[k][c]), None)
        if k is None:
            continue
        rows[r], rows[k] = rows[k], rows[r]
        inverse = pow(rows[r][c], P - 2, P)
        rows[r] = [x * inverse % P for x in rows[r]]
        for k in range(len(rows)):
            if k != r and rows[k][c]:
                f = rows[k][c]
                rows[k] = [(x - f * y) % P for x, y in zip(rows[k], rows[r])]
        pivots.append(c)
        r += 1
    free = [c for c in range(columns) if c not in pivots]
    null = []
    for f in free:
        vector = [0] * columns
        vector[f] = 1
        for k, c in enumerate(pivots):
            vector[c] = -rows[k][f] % P
        null.append(vector)
    return r, null


def analyse(unknown, outputs, load, *, friction_heat=True, kt_equals_ke=True, order=16, seed=1,
            excitation=True):
    """Rank for ``unknown`` parameters plus the initial state (and load when unknown).

    load: "known" (torque sensor or declared-idle test), "constant", or "arbitrary".
    """
    rng = random.Random(seed)
    names = list(unknown) + ["i0", "w0", "Tw0", "Th0"]
    count = {"known": 0, "constant": 1, "arbitrary": order - 1}[load]
    names += [f"load{k}" for k in range(count)]
    position = {n: k for k, n in enumerate(names)}
    size = len(names)

    def number(name=None):
        g = [0] * size
        if name in position:
            g[position[name]] = 1
        return Dual(rng.randrange(1, P), g)

    zero = Dual(0, [0] * size)
    theta = {n: number(n) for n in ("R", "Ke", "Kt", "Tc", "B", "G", "b_i", "s_w", "b_T",
                                    "iL", "iJ", "iCw", "iCh", "gwh", "a", "T0", "Ta", "eta")}
    if kt_equals_ke:
        theta["Kt"] = theta["Ke"]
    if not friction_heat:
        theta["eta"] = zero
    voltage = [number() for _ in range(order if excitation else 1)]
    voltage += [zero] * (order - len(voltage))
    torque = [number(f"load{k}") if (load != "constant" or k == 0) else zero for k in range(order)]
    x = {n: [number(n + "0")] for n in ("i", "w", "Tw", "Th")}
    t = theta

    def constant(value, k):
        return value if k == 0 else zero

    def product(a, b, k):
        out = zero
        for j in range(k + 1):
            out = out + a[j] * b[k - j]
        return out

    hot, square, resistive, coulomb = [], [], [], []
    for k in range(order - 1):
        i, w, tw, th = (x[n] for n in ("i", "w", "Tw", "Th"))
        hot.append(t["R"] * (constant(Dual(1, [0] * size), k) + t["a"] * (tw[k] - constant(t["T0"], k))))
        resistive.append(product(hot, i, k))
        square.append(product(resistive, i, k))
        coulomb.append(t["B"] * w[k] + constant(t["Tc"], k))
        inverse = Dual(pow(k + 1, P - 2, P), [0] * size)
        cooling = t["gwh"] * (tw[k] - th[k])
        x["i"].append(inverse * t["iL"] * (voltage[k] - resistive[k] - t["Ke"] * w[k]))
        x["w"].append(inverse * t["iJ"] * (t["Kt"] * i[k] - coulomb[k] - torque[k]))
        x["Tw"].append(inverse * t["iCw"] * (square[k] - cooling))
        x["Th"].append(inverse * t["iCh"] * (
            cooling + t["eta"] * product(coulomb, w, k) - t["G"] * (th[k] - constant(t["Ta"], k))))
    series = {
        "i": [c + constant(t["b_i"], k) for k, c in enumerate(x["i"])],
        "w": [c + t["s_w"] * c for c in x["w"]],
        "Th": [c + constant(t["b_T"], k) for k, c in enumerate(x["Th"])],
        "Tw": x["Tw"],
    }
    rows = [c.g for name in outputs for c in series[name]]
    rank, null = rank_and_nullspace(rows, size)
    not_identifiable = [n for k, n in enumerate(names) if any(v[k] for v in null) and n in unknown]
    return {"unknowns": size, "rank": rank, "deficiency": size - rank,
            "not_identifiable": not_identifiable}


def study():
    speed, heat = ("i", "w"), ("i", "w", "Th")
    physical = ("R", "Ke", "Tc", "B", "G")
    cases = {
        # Commissioning: are absolute parameters recoverable at all?
        "commissioning, Kt and Ke free, load constant, J unknown (V,i,w)":
            {"unknown": ("R", "Ke", "Kt", "B", "iL", "iJ"), "outputs": speed, "load": "constant"},
        "commissioning, reciprocity Kt=Ke, load constant, J unknown (V,i,w)":
            {"unknown": ("R", "Ke", "B", "iL", "iJ"), "outputs": speed, "load": "constant"},
        # Friction versus load: the central industrial ambiguity.
        "friction {Tc,B}, arbitrary load (V,i,w)": {"unknown": ("Tc", "B"), "outputs": speed, "load": "arbitrary"},
        "friction {Tc,B}, arbitrary load, no friction heat (V,i,w)":
            {"unknown": ("Tc", "B"), "outputs": speed, "load": "arbitrary", "friction_heat": False},
        "friction {Tc,B}, constant load (V,i,w)": {"unknown": ("Tc", "B"), "outputs": speed, "load": "constant"},
        "friction {Tc,B}, arbitrary load, +Th, no friction heat (P11 twin)":
            {"unknown": ("Tc", "B"), "outputs": heat, "load": "arbitrary", "friction_heat": False},
        "friction {Tc,B}, arbitrary load, +Th, friction heat":
            {"unknown": ("Tc", "B"), "outputs": heat, "load": "arbitrary"},
        "friction {Tc,B}, load known (V,i,w)": {"unknown": ("Tc", "B"), "outputs": speed, "load": "known"},
        # All physical faults together.
        "all physical, arbitrary load (V,i,w)": {"unknown": physical, "outputs": speed, "load": "arbitrary"},
        "all physical, arbitrary load, +Th": {"unknown": physical, "outputs": heat, "load": "arbitrary"},
        "all physical, arbitrary load, +Th, constant V":
            {"unknown": physical, "outputs": heat, "load": "arbitrary", "excitation": False},
        # Physical and sensor faults together.
        "all eight, arbitrary load, +Th": {"unknown": FAULTS, "outputs": heat, "load": "arbitrary"},
        "all eight, arbitrary load, +Th, without s_w":
            {"unknown": tuple(f for f in FAULTS if f != "s_w"), "outputs": heat, "load": "arbitrary"},
        "speed scale and Ke only, arbitrary load, +Th":
            {"unknown": ("Ke", "s_w"), "outputs": heat, "load": "arbitrary"},
        "all eight, load known, +Th": {"unknown": FAULTS, "outputs": heat, "load": "known"},
        "all eight, load known (V,i,w)": {"unknown": FAULTS, "outputs": speed, "load": "known"},
    }
    return {name: analyse(**case) for name, case in cases.items()}


if __name__ == "__main__":
    for name, result in study().items():
        print(f"{name:75s} rank {result['rank']}/{result['unknowns']}  lost: {result['not_identifiable']}")
