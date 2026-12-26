"""Closed-form results on fault assimilation in linear-Gaussian learners.

Model: y = J_h theta + J_f f + e, theta ~ N(0, S_h), f ~ N(0, S_f), e ~ N(0, R).
Everything here is exact for that model and only locally valid for a nonlinear plant.
"""

from __future__ import annotations

import numpy as np


def absorption_operator(Jh, Sh, Jf, Sf, R):
    """A[a, b]: expected change of healthy estimate a per unit of true (fixed) fault b."""
    S = Jh @ Sh @ Jh.T + Jf @ Sf @ Jf.T + R
    return Sh @ Jh.T @ np.linalg.solve(S, Jf)


def spectral_share(healthy, fault, noise):
    """Wiener share of the healthy learner at each frequency, from power spectra."""
    return healthy / (healthy + fault + noise)


def safe_functionals(Jh, Jf, tol=1e-9):
    """Orthonormal basis of the healthy directions learnable with zero fault leakage.

    l' theta has an unbiased estimator that ignores f entirely iff l is in the row space of
    M Jh, with M the projector onto the complement of range(Jf).
    """
    U, s, _ = np.linalg.svd(Jf, full_matrices=True)
    M = U[:, np.sum(s > tol * max(s.max(), 1)):]
    _, s, V = np.linalg.svd(M.T @ Jh, full_matrices=False)
    return V[s > tol * max(s.max(initial=0), 1)]


def overlap_angles(Jh, Jf):
    """Principal angles (degrees) between healthy and fault signatures. 0 means indistinguishable."""
    a, b = np.linalg.qr(Jh)[0], np.linalg.qr(Jf)[0]
    return np.degrees(np.arccos(np.clip(np.linalg.svd(a.T @ b, compute_uv=False), 0, 1)))


def confusion_floor(Jh, u, Jf, v, R):
    """Lower bound on (relative adaptation error + relative assimilation) for ANY learner."""
    d = Jh @ u - Jf @ v
    delta = np.sqrt(d @ np.linalg.solve(R, d))
    from scipy.stats import norm
    return 1.0 - (2 * norm.cdf(delta / 2) - 1)


def monotone_certificate(gain):
    """Largest |sum_k gain_k f_k| over all monotone f that start at 0 and total 1. Tight."""
    gain = np.atleast_2d(gain)
    tail = np.cumsum(gain[:, ::-1], axis=1)[:, ::-1]
    return np.abs(tail).max(1)


def session_gains(phi, prior, walk, start, noise, at=None):
    """Session-level closure learner: gains of the learned reference on past sessions.

    phi: (sessions, features) context of each session; prior: covariance of the map;
    fault: random walk with variance ``start`` then ``walk`` per session. Returns
    (gains, sd): reference at contexts ``at`` = gains @ y, with its posterior sd.
    """
    n = len(phi)
    at = phi if at is None else at
    steps = np.arange(1, n + 1)
    Kf = start + walk * np.minimum.outer(steps, steps)
    S = phi @ prior @ phi.T + Kf + noise * np.eye(n)
    cross = at @ prior @ phi.T
    G = np.linalg.solve(S, cross.T).T
    var = np.einsum("ij,jk,ik->i", at, prior, at) - np.einsum("ij,ij->i", G, cross)
    return G, np.sqrt(np.maximum(var, 0))
