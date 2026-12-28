"""Can the evidence be kept in constant memory? Each experiment is linearised once, folded into one 18 x 18 information
matrix, one vector and one number (single precision), and its raw data are thrown away. Verdicts are compared with the
full re-linearised calculation on the same episodes.

    python experiments/compact.py --seeds 3951:3958 --output results/full/compact.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import run as R  # sets thread limits and the path
import numpy as np

from seek import infer as F, policies as Q, study
from seek.menu import menu
from seek.model import I, N, noise_covariance
from seek.safety import Envelope

CFG = R.CFG
Q.SETTINGS["envelope"] = Envelope(encoder_margin=0.0)  # as in rounds 1 and 2


class Compact:
    def __init__(self, anchor):
        self.anchor, self.H, self.v, self.c, self.count = anchor, np.zeros((N, N), np.float32), np.zeros(N, np.float32), np.float32(0), 0
        self.centre = anchor.mean.copy()

    def fold(self, setup, z, theta):
        y0, S, A = setup.linear(self.anchor.base, theta)
        W = np.linalg.inv(noise_covariance(setup, A, CFG))
        e = z - y0 + S @ (theta - self.centre)  # linear data equation e = S (x - centre) + noise
        self.H += (S.T @ W @ S).astype(np.float32)
        self.v += (S.T @ W @ e).astype(np.float32)
        self.c += np.float32(e @ W @ e)
        self.count += len(z)

    def posterior(self):
        H, v = self.H.astype(float), self.v.astype(float)
        logs, means, fits = [], [], []
        for j in self.anchor.labels:
            m, P = self.anchor.prior(F.LABELS[j])
            m = m - self.centre
            K = np.linalg.inv(P)
            x = np.linalg.solve(H + K, v + K @ m)
            fit = float(self.c) - 2 * v @ x + x @ H @ x + (x - m) @ K @ (x - m)
            logs.append(F.LOG_PRIOR[j] - .5 * (fit + np.linalg.slogdet(np.eye(N) + H @ P)[1])), means.append(x + self.centre), fits.append(fit)
        p = np.exp(np.array(logs) - F.logsumexp(logs))
        o = np.argsort(-p)
        return F.Belief([self.anchor.labels[k] for k in o], p[o], [means[k] for k in o], None, min(fits), self.count)


def job(seed):
    q, anchor, _ = study.commissioned(seed, CFG)
    out = []
    for number, scenario in enumerate(study.SCENARIOS):
        machine, _ = study.episode(q, scenario, seed, number)
        r = Q.investigate(Q.Witness(), machine, anchor, CFG, menu(), Q.passive_phase(machine, anchor, CFG), keep=True)
        data, _, full = r["final"]
        c, theta = Compact(anchor), anchor.mean.copy()
        broad = anchor.prior(())[1]
        for name, size, _ in F.MODES.values():
            broad[I[name], I[name]] = max(broad[I[name], I[name]], size * size)
        for _ in range(4):  # only the first record is buffered
            H, g, _, _ = data.normal(theta, data.items[:1])
            theta = F.advance(theta, F.solve(H, g, theta, anchor.mean, broad)[0])
        for _ in range(3):  # re-linearise the buffered record at the leading explanation, then drop it
            first = Compact(anchor)
            first.fold(*data.items[0], theta)
            theta = first.posterior().mean[0]
        seconds = []
        for s, z in data.items:
            t = time.perf_counter()
            c.fold(s, z, theta)
            small = c.posterior()
            seconds.append(time.perf_counter() - t)
            theta = small.mean[0]
        a, b = Q.verdict(full, Q.SETTINGS), Q.verdict(small, Q.SETTINGS)
        truth = frozenset(study.SCENARIOS[scenario])
        out.append(dict(seed=seed, scenario=scenario, same=a[:2] == b[:2], full=a[0] == "resolved" and a[1] == truth, compact=b[0] == "resolved" and b[1] == truth,
                        full_error=a[0] == "resolved" and a[1] != truth, compact_error=b[0] == "resolved" and b[1] != truth,
                        gap=abs(full.classes().get(truth, 0) - small.classes().get(truth, 0)), ms=1000 * float(np.mean(seconds))))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    quiet = lambda: os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    with Pool(a.workers, initializer=quiet) as pool:
        rows = [r for x in pool.map(job, R.parse(a.seeds), chunksize=1) for r in x]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in ("same", "full", "compact", "full_error", "compact_error", "gap", "ms")}
    evidence = N * (N + 1) // 2 + N + 1
    summary.update(episodes=len(rows), evidence_numbers=evidence, evidence_bytes=4 * evidence, labels=len(F.LABELS),
                   anchor_bytes=4 * (13 + N * (N + 1) // 2 + N), work_matrices_bytes=4 * 3 * N * N)
    Path(a.output).write_text(json.dumps(dict(summary=summary, rows=rows)))
    print(json.dumps(summary, indent=0))
