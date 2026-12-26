"""NeuroCore side: a bank of difference-bound zones. Integers, additions, comparisons, minima.

One scalar channel is modelled as  y = h(c) + f + e  with |e| <= eps. ``h(c)`` is the healthy
value in context cell c (fixed in time), ``f`` a fault that only grows. With g_c = -h(c) every
statement about the unknowns z = 0, f, g_1..g_K is a difference constraint

    v_i - v_j <= D[i, j],

so the exact set of explanations is a shortest-path closed integer matrix D.
Time passing loosens row f. An observation tightens two entries. A negative cycle means
that no healthy map and no growing fault explain the data.
Node 0 is z, node 1 is f, node 2 + c is g_c.
"""

from __future__ import annotations

import numpy as np
from numba import njit

INF = 30000  # int16 with head room; one unit is 1/4096 in the channel's log unit
SCALE = 4096


@njit(cache=True)
def tighten(D, n, a, b, c):
    """Add v_a - v_b <= c and restore closure in O(n^2). False (and D untouched) if infeasible."""
    if c + D[b, a] < 0:
        return False
    if c >= D[a, b]:
        return True
    for i in range(n):
        left = D[i, a]
        if left >= INF:
            continue
        left += c
        for j in range(n):
            if D[b, j] < INF and left + D[b, j] < D[i, j]:
                D[i, j] = left + D[b, j]
    return True


@njit(cache=True)
def fresh_zone(size):
    D = np.full((size, size), INF, np.int32)
    for i in range(size):
        D[i, i] = 0
    D[0, 1] = 0  # f >= 0
    D[1, 0] = 0  # and f = 0 until declared otherwise
    return D


@njit(cache=True)
def elapse(D, n, growth):
    """The fault may have grown: v_f - v_j loosens. This is the delay operation of timed automata."""
    for j in range(n):
        if j != 1:
            D[1, j] = min(D[1, j] + growth, INF)


@njit(cache=True)
def forget_fault(D, n):
    """Project f out and reintroduce it as unknown but non-negative. Healthy knowledge is untouched."""
    for j in range(n):
        if j != 1:
            D[1, j] = INF
            D[j, 1] = D[j, 0]  # v_j - f <= v_j - z


@njit(cache=True)
def close(D, n):
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if D[i, k] < INF and D[k, j] < INF and D[i, k] + D[k, j] < D[i, j]:
                    D[i, j] = D[i, k] + D[k, j]


@njit(cache=True)
def observe(D, n, cell, low, high):
    """low <= h_cell + f <= high, i.e. f - g within [low, high]. Atomic: all or nothing.

    A closed zone stays non-empty under one interval iff neither bound contradicts it alone
    and low <= high, so both can be tested before anything is written.
    """
    g = 2 + cell
    if high + D[g, 1] < 0 or -low + D[1, g] < 0:
        return False
    tighten(D, n, 1, g, high)
    tighten(D, n, g, 1, -low)
    return True


@njit(cache=True)
def open_anchor(D, n, amount):
    """Verified replacement: the healthy level may shift, its shape over contexts stays."""
    for j in range(2, n):
        D[j, 0] = min(D[j, 0] + amount, INF)
        D[0, j] = min(D[0, j] + amount, INF)
    for j in range(n):
        if j != 1:
            D[1, j], D[j, 1] = D[0, j], D[j, 0]
    D[1, 0] = D[0, 1] = 0


# Outcome codes of one observation
OK, UNRELIABLE, RECEDED = 0, 1, 2


@njit(cache=True)
def run_channel(t, y, half, x, label, use, slope, x0, eps_cell, lipschitz, label_step, radius, cells, growth, patience,
                clean_until, reset_at, reset_until, reset_amount, session, sessions, D2, cx, cl, count, center, prior_width,
                certified_only, retain, check_t, check_ok):
    """Both growth directions of one channel over a record. Returns per-observation results.

    out columns: f_lo up, f_lo down, alive up, alive down, h_lo, h_hi (at the observed cell), reference, code, cell, commits
    """
    N = len(t)
    out = np.zeros((N, 10))
    snap = np.full((sessions, 3 * cells + 1), np.nan)
    miss = np.zeros(2, np.int64)
    dead = np.zeros(2, np.bool_)
    done = np.zeros(max(len(reset_at), 1), np.bool_)
    s_next = 0
    commits = 0
    # Two-phase commit: the zone runs ahead provisionally; a checkpoint holds what has been confirmed.
    safe = (D2.copy(), cx.copy(), cl.copy(), count.copy(), center.copy(), miss.copy(), dead.copy())
    c_next = 0
    for q in range(N):
        while c_next < len(check_t) and check_t[c_next] <= t[q]:
            if check_ok[c_next]:
                safe[0][:], safe[1][:], safe[2][:], safe[3][:] = D2, cx, cl, count
                safe[4][:], safe[5][:], safe[6][:] = center, miss, dead
            else:
                D2[:], cx[:], cl[:], count[:] = safe[0], safe[1], safe[2], safe[3]
                center[:], miss[:], dead[:] = safe[4], safe[5], safe[6]
            c_next += 1
        while s_next < sessions and t[q] >= (s_next + 1) * session:
            _snapshot(snap[s_next], cx, cl, center, count[0], cells)
            s_next += 1
        clean = t[q] < clean_until
        for e in range(len(reset_at)):
            if t[q] >= reset_at[e] and not done[e]:
                done[e] = True
                for d in range(2):
                    open_anchor(D2[d], 2 + count[0], reset_amount)
                    dead[d], miss[d] = False, 0
            if reset_at[e] <= t[q] < reset_until[e]:
                clean = True
        # 1. context cell: nearest known one, or a new one
        best, far = -1, 1e9
        for c in range(count[0]):
            if cl[c] == label[q] and abs(cx[c] - x[q]) < far:
                best, far = c, abs(cx[c] - x[q])
        if (best < 0 or far > radius) and count[0] < cells:
            c = count[0]
            cx[c], cl[c] = x[q], label[q]
            n = 2 + c
            for d in range(2):
                D = D2[d]
                for j in range(n + 1):
                    D[n, j] = D[j, n] = INF
                D[n, n] = 0
                if c == 0:
                    D[n, 0] = D[0, n] = prior_width
                for k in range(c):
                    gap = int(np.ceil(lipschitz * abs(cx[k] - cx[c]) * SCALE)) + (label_step if cl[k] != cl[c] else 0)
                    for j in range(n):
                        D[n, j] = min(D[n, j], gap + D[2 + k, j])
                        D[j, n] = min(D[j, n], D[j, 2 + k] + gap)
                for j in range(n):
                    if c == 0 and j == 1:
                        D[n, 1], D[1, n] = min(INF, prior_width + D[0, 1]), min(INF, prior_width + D[1, 0])
            count[0] += 1
            best, far = c, 0.0
            center[c] = 0.0
            if c:
                near = 0
                for k in range(c):
                    if abs(cx[k] - x[q]) + 1e3 * (cl[k] != label[q]) < abs(cx[near] - x[q]) + 1e3 * (cl[near] != label[q]):
                        near = k
                center[c] = center[near]
        n = 2 + count[0]
        value = y[q] - slope * (x[q] - x0)
        reach = half[q] + eps_cell + lipschitz * far
        # 2. both directions; outward rounding keeps the inclusion exact
        code = OK
        infeasible = 0
        for d in range(2):
            D, s = D2[d], 1 - 2 * d
            if not clean:
                elapse(D, n, growth)
            low, high = int(np.floor((s * value - reach) * SCALE)), int(np.ceil((s * value + reach) * SCALE))
            before = D[2 + best, 0] + D[0, 2 + best]
            if use[q] and observe(D, n, best, low, high):
                miss[d], dead[d] = 0, False
                commits += D[2 + best, 0] + D[0, 2 + best] < before
            elif use[q]:
                miss[d] += 1
                infeasible += 1
                if miss[d] >= patience:  # persistent contradiction: the fault receded, or never had this sign
                    forget_fault(D, n)
                    if observe(D, n, best, low, high):
                        miss[d], dead[d], code = 0, False, RECEDED
                    else:
                        dead[d] = True
        if infeasible == 2 and code == OK:
            code = UNRELIABLE
        # 3. certified healthy interval at this cell: hull over the directions still alive
        up, down = D2[0], D2[1]
        g = 2 + best
        lo_u, hi_u = -up[g, 0], up[0, g]
        lo_d, hi_d = -down[0, g], down[g, 0]
        lo, hi = min(lo_u, lo_d), max(hi_u, hi_d)
        if dead[0] and not dead[1]:
            lo, hi = lo_d, hi_d
        elif dead[1] and not dead[0]:
            lo, hi = lo_u, hi_u
        # 4. the reference moves only as far as the certificate forces it
        for c in range(count[0]):
            gc = 2 + c
            a, b = min(-up[gc, 0], -down[0, gc]), max(up[0, gc], down[gc, 0])
            if dead[0] and not dead[1]:
                a, b = -down[0, gc], down[gc, 0]
            elif dead[1] and not dead[0]:
                a, b = -up[gc, 0], up[0, gc]
            if not certified_only:  # nominal: what would hold if there were no fault at all
                p, r = max(-up[gc, 0], -down[0, gc]), min(up[0, gc], down[gc, 0])
                if p <= r:
                    a, b = p, r
                if a > -INF // 2 and b < INF // 2:
                    center[c] = 0.5 * (a + b) / SCALE
                    continue
            center[c] = min(max(center[c], a / SCALE), b / SCALE)
        if retain > 0:  # optional: every healthy level may itself move by this much per observation
            for D in (up, down):
                for c in range(2, n):
                    for j in range(n):
                        if j != c:
                            D[c, j] = min(D[c, j] + retain, INF)
                            D[j, c] = min(D[j, c] + retain, INF)
        out[q, 0], out[q, 1] = -D2[0][0, 1] / SCALE, -D2[1][0, 1] / SCALE
        out[q, 2], out[q, 3] = not dead[0], not dead[1]
        out[q, 4], out[q, 5] = lo / SCALE, hi / SCALE
        out[q, 6], out[q, 7], out[q, 8], out[q, 9] = center[best] + slope * (x[q] - x0), code, best, commits
    while s_next < sessions:
        _snapshot(snap[s_next], cx, cl, center, count[0], cells)
        s_next += 1
    return out, snap


@njit(cache=True)
def _snapshot(row, cx, cl, center, count, cells):
    row[0] = count
    for c in range(count):
        row[1 + c], row[1 + cells + c], row[1 + 2 * cells + c] = cx[c], cl[c], center[c]
