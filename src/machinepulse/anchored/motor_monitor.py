"""Anchored diagnosis for a DC motor from window-rate energy and momentum balances.

Inference model (all quantities are 1 s means; W is the window length)

    electrical  V = Rn e^rho (1 + a(Tw-25)) (i - b_i) + Kn e^kap (1 - b(Th-25)) w e^-s
    winding     Cw dTw = [<i^2> R(Tw) - (Tw-Th)/Rwh] W
    housing     Ch dTh = [(Tw-Th)/Rwh + tau_f(w) e^phi w - (Th-Ta)/(Rha e^gam)] W
    idle test   K(Th)(i - b_i) = tau_f(w) e^phi                 (load declared zero)
    torque      K(Th)(i - b_i) = tau_f(w) e^phi + tau_load      (only with a torque sensor)

The unknown process load appears in none of the first three lines. That is the point:
no assumption about load is needed until a torque sensor or an idle test supplies it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from neurocore.anchored import AnchoredFilter, FaultSpace, box_distance, diagnose

FAULTS = ("resistance", "magnet", "friction", "cooling", "current_sensor", "speed_sensor", "temperature_sensor")
TW, TH, LCH, LRW = range(4)
F0 = 4
RHO, KAP, PHI, GAM, BI, SW, BT = range(F0, F0 + 7)
N = F0 + 7
ALPHA, BETA = 0.0039, 0.0015  # copper handbook value, nominal ferrite value


@dataclass(frozen=True)
class Settings:
    """Physical healthy tolerances first, statistics second. Development seeds only."""

    margin: tuple[float, ...] = (0.045, 0.015, 0.19, 0.11, 0.04, 0.015, 1.1)
    design: tuple[float, ...] = (0.15, 0.06, 0.55, 0.40, 0.18, 0.05, 4.5)
    threshold: float = 4.0
    # Prior, drift and event scales are fixed fractions of each design fault. Any other
    # choice silently prefers one explanation of a slow ramp over another.
    prior_ratio: float = 0.2
    walk_ratio: float = 0.012
    event_ratio: float = 0.65
    event_level: float = 3.5
    voltage_floor: float = 0.02
    timing_uncertainty: float = 0.25  # unknown current/voltage/speed skew, in windows
    temperature_sd: float = 0.35
    friction_sd: float = 0.0012
    torque_sd: float = 0.0025
    thermal_walk: tuple[float, float] = (0.05, 0.015)


DEFAULT = Settings()
PARAMETERS = ("R", "Ke", "Tc", "B", "Rha", "Ch", "Rwh", "Cw", "beta")
M = len(PARAMETERS)
CENTER = np.log([0.9, 0.052, 0.010, 2.5e-5, 3.0, 180.0, 1.2, 40.0, BETA])
SPREAD = np.array([0.4, 0.3, 0.6, 0.6, 0.3, 0.3, 0.3, 0.3, 0.3])


def run_filter(records, theta, zero_current, settings, *, sensors=("Th", "test"), faults=True,
               voltage_sd=None, anchored=True, torque_cal=None, pin_faults=False):
    """Causal window-rate filter. ``theta`` is log-parameters, one row per record.

    ``pin_faults`` keeps the linearisation point at the healthy machine. It is for Fisher
    analysis only: a filter wandering along an unobservable direction otherwise appears
    to gain information it does not have.
    sensors: any of "Th" (housing + ambient), "test" (idle/standstill), "torque".
    """
    d, ok = records.data, records.valid
    count, steps = d["V"].shape
    r0, k0, tc, visc, rha, ch, rwh, cw, beta = np.exp(np.broadcast_to(theta, (count, 9))).T
    inertia = 2.0e-4
    use_heat, use_test, use_torque = (s in sensors for s in ("Th", "test", "torque"))
    current = d["i"] - zero_current[:, None]
    square = d["i2"] - 2 * zero_current[:, None] * d["i"] + zero_current[:, None] ** 2
    mean, cov = np.zeros((count, N)), np.zeros((count, N, N))
    start = d["Th"][:, 0] if use_heat else np.full(count, 40.0)
    mean[:, TH], mean[:, TW] = start, start + (3.0 if faults else 0.0)
    initial = np.zeros(N)
    initial[[TW, TH]] = (4.0, 0.7) if use_heat else (25.0, 20.0)
    walk, widen = np.zeros(N), np.zeros(N)
    walk[[TW, TH]] = np.square(settings.thermal_walk)
    if faults:
        initial[[LCH, LRW]] = 0.05
        design = np.asarray(settings.design)
        initial[F0:] = settings.prior_ratio * design
        walk[F0:] = np.square(settings.walk_ratio * design)
        widen[F0:] = np.square(settings.event_ratio * design)
    cov[:, np.arange(N), np.arange(N)] = initial**2
    flt = AnchoredFilter(mean, cov, event_level=settings.event_level)
    r_volt = np.square(np.maximum(voltage_sd if voltage_sd is not None else 0.0, settings.voltage_floor))
    means, covs, white = np.empty((count, steps, 7)), np.empty((count, steps, 7, 7)), np.empty((count, steps, 3))
    eye = np.eye(N)
    everyone = np.ones(count, bool)
    electrical = ok["E"]
    last_w, last_i, last_sq = d["w"][:, 0], current[:, 0], square[:, 0]
    for k in range(steps):
        # --- physics prediction driven by measured current and speed ---
        seen = electrical[:, k]
        i_before = last_i
        i = last_i = np.where(seen, current[:, k], last_i)
        sq = last_sq = np.where(seen, square[:, k], last_sq)
        w, w_before = np.where(seen, d["w"][:, k], last_w), last_w
        last_w = w
        x = flt.x
        ambient = d["Ta"][:, k] if use_heat else 25.0
        hot = 1 + ALPHA * (x[:, TW] - 25)
        r = r0 * np.exp(x[:, RHO])
        true_i, true_w = i - x[:, BI], w * np.exp(-x[:, SW])
        true_sq = np.maximum(sq - 2 * x[:, BI] * i + x[:, BI] ** 2, 0)
        drag = (tc + visc * true_w) * np.exp(x[:, PHI]) * (true_w > 1)
        copper = r * hot * true_sq
        flow = (x[:, TW] - x[:, TH]) / (rwh * np.exp(x[:, LRW]))
        leak = (x[:, TH] - ambient) / (rha * np.exp(x[:, GAM]))
        capacity = ch * np.exp(x[:, LCH])
        net = flow + drag * true_w - leak
        new = x.copy()
        new[:, TW] += (copper - flow) / cw
        new[:, TH] += net / capacity
        J = np.broadcast_to(eye, (count, N, N)).copy()
        J[:, TW, TW] += (r * ALPHA * true_sq - 1 / (rwh * np.exp(x[:, LRW]))) / cw
        J[:, TW, TH] = 1 / (rwh * np.exp(x[:, LRW])) / cw
        J[:, TW, LRW] = flow / cw
        J[:, TW, RHO] = copper / cw
        J[:, TW, BI] = -2 * r * hot * true_i / cw
        J[:, TH, TW] = 1 / (rwh * np.exp(x[:, LRW])) / capacity
        J[:, TH, TH] += (-1 / (rwh * np.exp(x[:, LRW])) - 1 / (rha * np.exp(x[:, GAM]))) / capacity
        J[:, TH, LRW] = -flow / capacity
        J[:, TH, LCH] = -net / capacity
        J[:, TH, PHI] = drag * true_w / capacity
        J[:, TH, GAM] = leak / capacity
        J[:, TH, SW] = -(drag + visc * true_w * np.exp(x[:, PHI])) * true_w / capacity
        flt.predict(new, J, walk)

        # --- electrical balance ---
        x = flt.x
        r = r0 * np.exp(x[:, RHO])
        hot = 1 + ALPHA * (x[:, TW] - 25)
        ke = k0 * np.exp(x[:, KAP]) * (1 - beta * (x[:, TH] - 25))
        emf = ke * w * np.exp(-x[:, SW])
        amps = i - x[:, BI]
        row = np.zeros((count, N))
        row[:, TW] = r * ALPHA * amps
        row[:, TH] = -beta * k0 * np.exp(x[:, KAP] - x[:, SW]) * w
        row[:, RHO] = r * hot * amps
        row[:, KAP], row[:, SW], row[:, BI] = emf, -emf, -r * hot
        usable = seen if use_test else seen & ~records.zero[:, k] & ~records.idle[:, k]
        # A skewed clock turns every transient into a residual; price that in as noise.
        skew = (settings.timing_uncertainty**2) * (
            np.square(r0 * (i - i_before)) + np.square(k0 * (w - w_before)))
        white[:, k, 0] = flt.update(d["V"][:, k] - r * hot * amps - emf, row, r_volt + skew, usable)

        # --- housing temperature ---
        if use_heat:
            row = np.broadcast_to(eye[TH] + eye[BT], (count, N))
            white[:, k, 1] = flt.update(
                d["Th"][:, k] - flt.x[:, TH] - flt.x[:, BT], row, settings.temperature_sd**2, ok["Th"][:, k])

        # --- torque balance, only when the load is actually known ---
        steady = seen & (np.abs(w - w_before) < 3.0) & (w > 50) & (k > 0)
        known, load, variance = np.zeros(count, bool), np.zeros(count), np.full(count, settings.friction_sd**2)
        if use_test:
            known = records.idle[:, k] & steady
        if use_torque:
            extra = steady & ok["torque"][:, k] & ~records.idle[:, k] & ~records.zero[:, k]
            reading = d["torque"][:, k]
            if torque_cal is not None:
                reading = torque_cal[:, 0] + torque_cal[:, 1] * reading
            load = np.where(extra, reading, load)
            variance = np.where(extra, settings.torque_sd**2, variance)
            known = known | extra
        x = flt.x
        ke = k0 * np.exp(x[:, KAP]) * (1 - beta * (x[:, TH] - 25))
        amps, omega = i - x[:, BI], w * np.exp(-x[:, SW])
        drag = (tc + visc * omega) * np.exp(x[:, PHI])
        row = np.zeros((count, N))
        row[:, KAP], row[:, BI], row[:, PHI] = ke * amps, -ke, -drag
        row[:, SW] = visc * omega * np.exp(x[:, PHI])
        error = ke * amps - drag - load - inertia * (w - w_before)
        white[:, k, 2] = flt.update(-error, row, variance, known & everyone)
        if faults and k > 2:
            flt.open_plasticity(widen)
        if not anchored:  # ablation: adaptive re-baselining, "healthy" follows the estimate
            flt.x[:, F0:] *= 0.98
        if pin_faults:
            flt.x[:, F0:] = 0.0
        means[:, k], covs[:, k] = flt.marginal(np.arange(F0, N))
    return means, covs, white


def huber(z, c=2.5):
    return np.where(np.abs(z) <= c, z, np.sign(z) * np.sqrt(np.maximum(2 * c * np.abs(z) - c * c, 0)))


def direct_start(records, zero_current):
    """Closed-form start: V on (i, w) and idle K i on (1, w); thermal values stay at the prior."""
    d = records.data
    theta = np.tile(CENTER, (len(zero_current), 1))
    for r in range(len(theta)):
        ok = records.valid["E"][r] & ~records.zero[r]
        i, w, housing = d["i"][r] - zero_current[r], d["w"][r], d["Th"][r]
        calm = ok & (np.abs(np.gradient(w)) < 2)
        design = np.c_[i * (1 + ALPHA * (housing + 4 - 25)), w * (1 - BETA * (housing - 25))][calm]
        resistance, ke = np.linalg.lstsq(design, d["V"][r][calm], rcond=None)[0]
        test = calm & records.idle[r]
        k_hot = ke * (1 - BETA * (housing[test] - 25))
        tc, visc = np.linalg.lstsq(np.c_[np.ones(test.sum()), w[test]], k_hot * i[test], rcond=None)[0]
        theta[r, :4] = np.log(np.maximum([resistance, ke, tc, visc], [0.1, 0.005, 1e-3, 2e-6]))
    return theta


def commission(records, settings: Settings = DEFAULT):
    """Identify each machine from its own healthy run: standstill zero, idle sweep, load."""
    machine = records.machine
    count = len(machine)
    zero = np.array([records.data["i"][r, records.zero[r] & records.valid["E"][r]] for r in range(count)],
                    dtype=object)
    # The first standstill second still contains deceleration, hence the median.
    zero_current = np.array([np.median(z.astype(float)) for z in zero])

    class View:
        pass

    def white_residual(theta, zero_now, copies):
        view = View()
        view.data = {k: np.repeat(v, copies, 0) for k, v in records.data.items()}
        view.valid = {k: np.repeat(v, copies, 0) for k, v in records.valid.items()}
        view.idle, view.zero = np.repeat(records.idle, copies, 0), np.repeat(records.zero, copies, 0)
        out = run_filter(view, theta, np.repeat(zero_now, copies), settings, faults=False)[2]
        return huber(out).reshape(len(theta), -1)

    # Batched damped Gauss-Newton: all machines and all perturbations in one filter pass.
    theta = direct_start(records, zero_current)
    damping = np.full(count, 1e-2)
    points = np.vstack([np.zeros(M), 0.01 * np.eye(M)])
    best = None
    for _ in range(9):
        trial = (theta[:, None] + points[None]).reshape(-1, M)
        value = white_residual(trial, zero_current, M + 1).reshape(count, M + 1, -1)
        prior = ((trial - CENTER) / SPREAD).reshape(count, M + 1, M)
        value = np.concatenate([value, prior], 2)
        cost = np.sum(value[:, 0] ** 2, 1)
        if best is None:
            best = [cost.copy(), theta.copy(), None, None]
        jac = (value[:, 1:] - value[:, :1]) / 0.01
        gram, right = jac @ np.swapaxes(jac, 1, 2), np.einsum("bjt,bt->bj", jac, value[:, 0])
        improved = (cost <= best[0]) | np.array([best[2] is None] * count)
        if best[2] is None:
            best[2], best[3] = gram, right
        for r in np.flatnonzero(improved):
            best[0][r], best[1][r], best[2][r], best[3][r] = cost[r], theta[r], gram[r], right[r]
        damping = np.where(improved, damping / 5, damping * 10)
        diagonal = np.einsum("bjj->bj", best[2])
        system = best[2] + damping[:, None, None] * diagonal[:, None, :] * np.eye(M)
        theta = best[1] - np.linalg.solve(system, best[3][..., None])[..., 0].clip(-0.7, 0.7)
    out = white_residual(best[1], zero_current, 1).reshape(count, -1, 3)
    electrical = out[:, 100:, 0] * settings.voltage_floor
    # Torque-sensor offset and gain relative to this motor's own electrical torque.
    d, torque_cal = records.data, np.tile([0.0, 1.0], (count, 1))
    for q in range(count):
        k0, tc, visc, beta = np.exp(best[1][q, [1, 2, 3, 8]])
        w = d["w"][q]
        use = (records.valid["E"][q] & records.valid["torque"][q] & ~records.zero[q] & (w > 50)
               & (np.abs(np.gradient(w)) < 1.0))
        balance = (k0 * (1 - beta * (d["Th"][q] - 25)) * (d["i"][q] - zero_current[q]) - tc - visc * w)[use]
        torque_cal[q] = np.linalg.lstsq(np.c_[np.ones(use.sum()), d["torque"][q][use]], balance, rcond=None)[0]
    # Robust scale: 1.4826 MAD, inflated for error that a white-noise model misses.
    voltage_sd = 1.5 * 1.4826 * np.median(np.abs(electrical), axis=1)
    return {"theta": best[1], "zero": zero_current, "voltage_sd": voltage_sd, "torque_cal": torque_cal,
            # Quality gate: refuse to anchor a machine whose own healthy run is unexplained.
            "accepted": voltage_sd < 0.06,
            "sd": np.sqrt(np.einsum("bjj->bj", np.linalg.inv(best[2])))}


class MotorMonitor:
    def __init__(self, settings: Settings = DEFAULT, sensors=("Th", "test"), anchored=True):
        self.settings, self.sensors, self.anchored = settings, sensors, anchored
        self.space = FaultSpace(FAULTS, settings.margin, settings.design)
        self.model = None

    def score(self, records, model):
        m = records.machine
        mean, cov, _ = run_filter(records, model["theta"][m], model["zero"][m], self.settings,
                                  sensors=self.sensors, voltage_sd=model["voltage_sd"][m],
                                  anchored=self.anchored, torque_cal=model["torque_cal"][m])
        return box_distance(mean, cov, self.settings.margin), mean, cov

    def diagnose(self, mean, cov):
        return diagnose(mean, cov, self.space, self.settings.threshold)


__all__ = ["FAULTS", "MotorMonitor", "Settings", "commission", "run_filter"]
