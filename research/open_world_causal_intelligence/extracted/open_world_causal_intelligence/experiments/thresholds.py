"""Thresholds of the rivals from development episodes with healthy motors and known causes only (never from unknown faults)."""
import json
import sys

import numpy as np

R = [r for f in sys.argv[1:] for r in json.load(open(f))["rows"]]
healthy = lambda r: not r["truth_known"]
get = lambda m, f, keep=lambda r: True: np.array([f(r) for r in R if r["method"] == m and keep(r)])
q = lambda v: round(float(np.quantile(v, .95)), 2)
print(json.dumps(dict(detect=q(get("residual bank", lambda r: r["stat"], healthy)), reject=q(get("residual bank", lambda r: r["fit"])),
                      misfit=q(get("closed greedy", lambda r: r["stat"])), change=q(get("change detection", lambda r: max(r["track"]), healthy)))))
