"""run.py --seeds 201:210 --output results/x.json [--suite main|limited|mismatch|outside] [--policies a,b] [--set key=value]"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from seek import policies as Q, study  # noqa: E402
from seek.infer import LABELS  # noqa: E402
from seek.menu import menu  # noqa: E402
from seek.safety import Envelope, duty_warning  # noqa: E402

CFG = json.loads((ROOT / os.environ.get("SEEK_CONFIG", "configs/noise.json")).read_text())

DUTY = next(e for e in menu() if e.name == "watch 10 min")

only = set()  # inherited by the worker processes


def job(args):
    seed, suite, names, extra, correlated = args
    settings = {**Q.SETTINGS, **extra}
    q, anchor, chi = study.commissioned(seed, CFG, 1.0 if suite == "mismatch" else 0.0)
    experiments = menu({"limited": (), "notools": ("uncouple", "lock"), "regreased": ("uncouple", "lock")}.get(suite, ("uncouple", "lock", "tool")))
    book = {"outside": study.OUTSIDE, "regreased": study.REGREASED}.get(suite, study.SCENARIOS)
    base_number = {"outside": 100, "regreased": 200}.get(suite, 0)
    if suite == "regreased":
        anchor = anchor.without_friction_baseline()
    rows = []
    for number, scenario in enumerate(book):
        if only and scenario not in only:
            continue
        machine, truth = study.episode(q, scenario, seed, base_number + number, suite == "regreased")
        start = Q.passive_phase(machine, anchor, CFG, correlated)
        warning, predicted = duty_warning(anchor.base, start[2], start[1], Envelope())
        alone = study.fork(machine)
        alone.peak[:] = (-1e9, 0, 0)
        for _ in range(12):  # what two hours of normal duty would do without any experiment
            alone.execute(DUTY)
        duty = dict(warning=warning, predicted=predicted, true=float(alone.peak[0]))
        for name, policy in Q.policies().items():
            if names and name not in names:
                continue
            r = Q.investigate(policy, study.fork(machine), anchor, CFG, experiments, start, settings, np.random.default_rng([seed, 3, number]))
            r["classes"] = [[sorted(c), round(p, 5)] for c, p in r["classes"].items() if p > 1e-4]
            r["cause"] = None if r["cause"] is None else sorted(r["cause"])
            if name == "witness":
                r["planner"] = [{k: ([[["+".join(l) or "healthy" for l in n], d, t] for n, d, t in v] if k in ("impossible", "blocked") else v)
                                 for k, v in rec.items()} for rec in policy.log]
            rows.append(dict(seed=seed, scenario=scenario, policy=name, truth=sorted(study.SCENARIOS.get(scenario, ("outside",))), duty=duty, **r))
    return dict(seed=seed, chi=chi, rows=rows)


def parse(text):
    if ":" in text:
        a, b = map(int, text.split(":"))
        return list(range(a, b + 1))
    return [int(x) for x in text.split(",")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--suite", default="main", choices=["main", "limited", "mismatch", "outside", "notools", "regreased"])
    p.add_argument("--policies", default="")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--white", action="store_true", help="ablation: treat correlated noise as white")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--encoder-margin", type=float, default=0.0, help="0 reproduces rounds 1 and 2; 0.1 is the corrected screen")
    p.add_argument("--scenarios", default="", help="comma-separated subset")
    a = p.parse_args()
    only.update(filter(None, a.scenarios.split(",")))
    extra = {k: float(v) if "." in v else int(v) for k, v in (s.split("=") for s in a.set)}
    extra["envelope"] = Envelope(encoder_margin=a.encoder_margin)
    names = set(filter(None, a.policies.split(",")))
    t = time.time()
    quiet = lambda: os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # HiGHS prints from C++
    with Pool(a.workers, initializer=quiet) as pool:
        out = pool.map(job, [(s, a.suite, names, extra, not a.white) for s in parse(a.seeds)], chunksize=1)
    result = dict(suite=a.suite, settings={**Q.SETTINGS, **extra, "envelope": vars(extra["envelope"])}, seconds=time.time() - t, chi=[o["chi"] for o in out], rows=[r for o in out for r in o["rows"]])
    Path(a.output).write_text(json.dumps(result))
    import summarise
    summarise.show(result)
