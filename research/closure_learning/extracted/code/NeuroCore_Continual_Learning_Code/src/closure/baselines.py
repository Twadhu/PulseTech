"""Conventional ways to keep a healthy reference up to date.

Each takes the frozen monitor's fault posterior (same measurements, same model) and learns
a reference ``r``; the alarm statistic is the frozen composite test around ``r``.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .learner import MAP, box_distance


@njit(cache=True)
def _track(mean, cov, phi, half, mode, gate, rate, fast_rate, session, reset_at, reset_mask, settle,
           wc, wf, W, C, noise):
    """mode 0: exponential; 1: dual memory; 2: Bayesian regression on context."""
    K, nw = len(mean), len(wc)
    stat, ref = np.empty(K), np.zeros((K, 7))
    r, fast, base = np.zeros(7), np.zeros(7), np.zeros(7)
    snaps = np.zeros((K // session, 7 + nw))
    h = np.zeros(nw)
    alarmed = 0
    for k in range(K):
        now = base + r
        for a in range(nw):
            now[wc[a]] += W[a] * phi[k, wf[a]]
        for e in range(len(reset_at)):
            if reset_at[e] + settle == k:  # verified maintenance: re-read the replaced part
                for j in range(7):
                    if reset_mask[e, j]:
                        base[j] += np.median(mean[k - settle // 2:k, j] - now[j])
        now = base + r
        for a in range(nw):
            now[wc[a]] += W[a] * phi[k, wf[a]]
        ref[k] = now
        stat[k] = box_distance((mean[k] - now).reshape(1, 7), cov[k:k + 1], half)[0]
        settling = False
        for e in range(len(reset_at)):
            settling = settling or (reset_at[e] <= k < reset_at[e] + settle)
        bad = stat[k] > 4.0
        alarmed += bad
        if not (gate and bad) and not settling:
            error = mean[k] - now
            if mode == 0:
                r += rate * error
            elif mode == 1:
                fast += fast_rate * (mean[k] - base - fast)
            else:
                for j in range(7):
                    h[:] = 0
                    for a in range(nw):
                        if wc[a] == j:
                            h[a] = phi[k, wf[a]]
                    if not np.any(h != 0):
                        continue
                    ch = C @ h
                    s = h @ ch + noise[j] + cov[k, j, j]
                    now_j = base[j]
                    for a in range(nw):
                        now_j += W[a] * h[a]
                    W += ch / s * (mean[k, j] - now_j)
                    C -= np.outer(ch, ch) / s
        if (k + 1) % session == 0:
            if mode == 1:  # slow memory accepts the fast one after a session without alarms
                if not gate or alarmed < 0.02 * session:
                    r[:] = 0.5 * r + 0.5 * fast
                alarmed = 0
            s = (k + 1) // session - 1
            snaps[s, :7], snaps[s, 7:] = base + r, W
    return stat, ref, snaps


# Settings chosen on the development seeds from a small grid (results/development_choices.json).
CONVENTIONAL = {
    "unrestricted": dict(mode=0, gate=False, tau=2400.0),
    "gated": dict(mode=0, gate=True, tau=9600.0),
    "dual_memory": dict(mode=1, gate=True, tau_fast=900.0),
    "context_ungated": dict(mode=2, gate=False, noise_scale=600.0),
    "context_gated": dict(mode=2, gate=True, noise_scale=600.0),
    "context_gated_tight": dict(mode=2, gate=True, noise_scale=600.0),
}


def follow(result, phi, margin, *, mode, gate, tau=2400.0, tau_fast=300.0, keep=5, session=1200,
           resets=None, start=None, noise_scale=60.0):
    """Returns statistic (rows, K), reference (rows, K, 7) and per-session snapshots."""
    maps = MAP if mode == 2 else ()
    wc, wf = np.array([c for c, _ in maps], int), np.array([a for _, a in maps], int)
    sd = np.array([0.35] * 10 + [0.03, 0.03])[:len(maps)]
    noise = noise_scale * np.square(np.array([0.01, 0.005, 0.05, 0.05, 0.02, 0.005, 0.4]))
    out = []
    for r in range(len(result.mean)):
        W, C = (np.zeros(len(maps)), np.diag(sd**2)) if start is None else (start[0][r].copy(), start[1][r].copy())
        plan = resets[r] if resets else []
        at = np.array([t // keep for t, _ in plan], int)
        mask = np.array([m for _, m in plan], bool).reshape(len(plan), 7)
        out.append(_track(result.mean[r].astype(float), result.cov[r].astype(float), phi[r][::keep].copy(),
                          np.asarray(margin, float), mode, gate, keep / tau, keep / tau_fast, session // keep,
                          at, mask, 600 // keep, wc, wf, W, C, noise))
    return tuple(np.stack(q) for q in zip(*out, strict=True))
