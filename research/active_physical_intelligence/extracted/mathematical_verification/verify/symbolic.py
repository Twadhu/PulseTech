"""Symbolic checks of the motor model and of the ambiguity results. Every check asserts.

    python verify/symbolic.py
"""
import sympy as sp

done = []


def check(name, value):
    assert value, name
    done.append(name)
    print("ok ", name)


zero = lambda e: sp.simplify(sp.expand(e)) == 0
t = sp.symbols("t", positive=True)
R, L, K, J, b, tc, Gw, Ga, Cw, Ch, alpha, eta = sp.symbols("R L K J b tc Gw Ga Cw Ch alpha eta", positive=True)
Ta, T0 = sp.symbols("Ta T0", real=True)
v, i, w, Tw, Th, load = (sp.Function(n)(t) for n in ("v", "i", "w", "Tw", "Th", "tau"))


def residuals(v, i, w, Tw, Th, load, R, L, K, J, b, tc, Gw, Ga, Cw, Ch, extra=0):
    Rh = R * (1 + alpha * (Tw - T0))
    return (L * i.diff(t) + Rh * i + K * w - v,
            J * w.diff(t) - K * i + b * w + tc + load,
            Cw * Tw.diff(t) - Rh * i**2 + Gw * (Tw - Th),
            Ch * Th.diff(t) - Gw * (Tw - Th) - eta * (b * w + tc) * w + Ga * (Th - Ta) - extra)


base = residuals(v, i, w, Tw, Th, load, R, L, K, J, b, tc, Gw, Ga, Cw, Ch)

# 1. Dimensions, as exponents of (kg, m, s, A, K).
D = lambda *e: sp.Matrix(e)
u = dict(v=D(1, 2, -3, -1, 0), i=D(0, 0, 0, 1, 0), w=D(0, 0, -1, 0, 0), T=D(0, 0, 0, 0, 1), s=D(0, 0, 1, 0, 0),
         R=D(1, 2, -3, -2, 0), L=D(1, 2, -2, -2, 0), K=D(1, 2, -2, -1, 0), J=D(1, 2, 0, 0, 0), b=D(1, 2, -1, 0, 0),
         tq=D(1, 2, -2, 0, 0), G=D(1, 2, -3, 0, -1), C=D(1, 2, -2, 0, -1))
volt = [u["L"] + u["i"] - u["s"], u["R"] + u["i"], u["K"] + u["w"]]
torque = [u["J"] + u["w"] - u["s"], u["K"] + u["i"], u["b"] + u["w"]]
watt = [u["C"] + u["T"] - u["s"], u["R"] + 2 * u["i"], u["G"] + u["T"], u["b"] + 2 * u["w"], u["tq"] + u["w"]]
check("dimensions: every voltage, torque and heat term agrees",
      all(x == u["v"] for x in volt) and all(x == u["tq"] for x in torque) and all(x == u["v"] + u["i"] for x in watt))

# 2. Energy: supplied power = stored + heat to air + friction heat not caught by the housing + shaft power.
stored = sp.diff(L * i**2 / 2 + J * w**2 / 2 + Cw * Tw + Ch * Th, t)
balance = v * i - stored - Ga * (Th - Ta) - (1 - eta) * (b * w + tc) * w - load * w
combination = -i * base[0] - w * base[1] - base[2] - base[3]
check("energy balance closes identically", zero(balance - combination))

# 3. Gauge theorem: unknown gains of voltage, current and speed sensors act like a change of units.
lv, li, lw = sp.symbols("lv li lw", positive=True)
pw = lv * li
new = residuals(lv * v, li * i, lw * w, Tw, Th, load * pw / lw, R * lv / li, L * lv / li, K * lv / lw, J * pw / lw**2,
                b * pw / lw**2, tc * pw / lw, Gw * pw, Ga * pw, Cw * pw, Ch * pw)
check("gauge: transformed parameters reproduce the scaled signals for every input",
      all(zero(n - f * o) for n, f, o in zip(new, (lv, pw / lw, pw, pw), base)))

# 4. Encoder scale: only K, J, b, tc and load move. With J free it equals magnet loss plus friction and load changes.
enc = residuals(v, i, lw * w, Tw, Th, load / lw, R, L, K / lw, J / lw**2, b / lw**2, tc / lw, Gw, Ga, Cw, Ch)
check("encoder error = magnet, inertia, friction and load change (exact)",
      all(zero(n - f * o) for n, f, o in zip(enc, (1, 1 / lw, 1, 1), base)))

# 5. Coupled shaft: friction may be traded for load, except through heat in the housing.
d = sp.Function("d")(w)
Rh = R * (1 + alpha * (Tw - T0))
mech = J * w.diff(t) - K * i + (b * w + tc + d) + (load - d)
check("friction d(w) and load -d(w) leave electrical and speed equations unchanged", zero(mech - base[1]))
heat = Ch * Th.diff(t) - Gw * (Tw - Th) - eta * (b * w + tc + d) * w + Ga * (Th - Ta) + eta * d * w
check("and the only trace is housing heat eta*d*w, cancelled by an equal unknown heat source", zero(heat - base[3]))

# 6. Constant ambient error and thermistor bias are the same shift unless resistance is anchored.
c = sp.symbols("c", real=True)
Rnew, anew = sp.symbols("Rn an", positive=True)
sol = sp.solve([Rnew * (1 - anew * T0 + anew * c) - R * (1 - alpha * T0), Rnew * anew - R * alpha], [Rnew, anew], dict=True)[0]
check("warm air (+c) = thermistor bias (+c) after moving R and alpha",
      zero(sol[Rnew] * (1 + sol[anew] * (Tw + c - T0)) - R * (1 + alpha * (Tw - T0))))

# 7. Full local rank without global uniqueness: housing response of the two-node thermal network.
s = sp.symbols("s")
H = Gw / (Cw * Ch * s**2 + (Cw * (Gw + Ga) + Ch * Gw) * s + Gw * Ga)
coef = sp.Matrix([Cw * Ch / Gw, Cw + Cw * Ga / Gw + Ch, Ga])
check("transfer function depends on three coefficients only",
      zero(1 / H - (coef[0] * s**2 + coef[1] * s + coef[2])))
jac = coef.jacobian([Gw, Ga, Ch]).det()
g2 = Cw**2 * Ga / (coef[0] * Gw)
ch2 = coef[0] * g2 / Cw
twin = coef.subs({Gw: g2, Ch: ch2}, simultaneous=True)
check("second global solution exists", all(zero(x) for x in (twin - coef)))
num = {Gw: sp.Rational(5, 6), Ga: sp.Rational(1, 3), Cw: 40, Ch: 180}
check("although the local Jacobian is regular", jac.subs(num) != 0)
print("     true (Gw, Ch) =", (0.8333, 180.0), " twin =", (round(float(g2.subs(num)), 4), round(float(ch2.subs(num)), 2)))

# 8. Separation with quadratic nuisance costs equals the Gaussian form (the identity behind the witness cuts).
import random
random.seed(1)
rnd = lambda r, k: sp.Matrix(r, k, lambda *_: sp.Rational(random.randint(-9, 9), 5))
spd = lambda k: (lambda A: A * A.T + sp.eye(k))(rnd(k, k))
n, m = 3, 2
Sa, Sb, N, Pa, Pb, dm = rnd(n, m), rnd(n, m), spd(n), spd(m), spd(m), rnd(n, 1)
xa, xb = sp.Matrix(sp.symbols("a:2")), sp.Matrix(sp.symbols("b:2"))
e = dm + Sa * xa - Sb * xb
q = sp.expand((e.T * N.inv() * e)[0] + 2 * (xa.T * Pa.inv() * xa)[0] + 2 * (xb.T * Pb.inv() * xb)[0])
opt = sp.solve([q.diff(z) for z in (*xa, *xb)], [*xa, *xb])
closed = (dm.T * (N + (Sa * Pa * Sa.T + Sb * Pb * Sb.T) / 2).inv() * dm)[0]
check("witness minimum = Mahalanobis separation with averaged predictive covariance", sp.simplify(q.subs(opt) - closed) == 0)
print(len(done), "checks passed")
