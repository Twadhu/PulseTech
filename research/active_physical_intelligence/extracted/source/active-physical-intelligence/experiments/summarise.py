"""Metrics. An episode counts as solved only if the exact set of causes is named with the required confidence."""
import json
import sys
from collections import Counter, defaultdict

import numpy as np


def score(r):
    truth, healthy = r["truth"], not r["truth"]
    if r["kind"] == "resolved":
        if r["cause"] == truth:
            return "solved"
        if healthy:
            return "false alarm"
        return "missed" if not r["cause"] else "wrong cause"
    return "unexplained" if r["kind"] == "unexplained" else "open"


def table(result, scenarios=None):
    group = defaultdict(list)
    for r in result["rows"]:
        if scenarios is None or r["scenario"] in scenarios:
            group[r["policy"]].append(r)
    out = {}
    for name, rows in group.items():
        c = Counter(score(r) for r in rows)
        n = len(rows)
        steps = [t for r in rows for t in r["trace"]]
        healthy = [r for r in rows if not r["truth"]]
        out[name] = dict(n=n, **{k: c[k] / n for k in ("solved", "open", "unexplained", "wrong cause", "missed", "false alarm")},
                         errors=(c["wrong cause"] + c["missed"] + c["false alarm"]) / n,
                         false_alarm_healthy=float(np.mean([score(r) == "false alarm" for r in healthy])) if healthy else None,
                         cost=float(np.mean([r["cost"] for r in rows])), minutes=float(np.mean([r["seconds"] for r in rows]) / 60),
                         energy_kj=float(np.mean([r["energy"] for r in rows]) / 1000), interventions=float(np.mean([len(r["trace"]) for r in rows])),
                         information=float(np.mean([t["information"] for t in steps])) if steps else 0.0,
                         entropy=float(np.mean([r["entropy"] for r in rows])), think_ms=float(1000 * np.sum([r["think"] for r in rows]) / max(len(steps), 1)),
                         covered=float(np.mean([any(k == r["truth"] and p >= .05 for k, p in r["classes"]) for r in rows])),
                         winding_max=float(max(r["peak"][0] for r in rows)), current_max=float(max(r["peak"][1] for r in rows)))
    return out


def show(result):
    print(f"{result['suite']}: {result['seconds']:.0f} s, commissioning chi2/n {np.mean(result['chi']):.2f} (max {np.max(result['chi']):.2f})")
    print(f"{'policy':20s}{'solved':>8s}{'open':>7s}{'unexp':>7s}{'wrong':>7s}{'miss':>7s}{'FA':>7s}{'cost':>7s}{'min':>7s}{'kJ':>7s}{'steps':>7s}{'nats':>7s}{'H':>6s}{'ms':>7s}{'Tw':>6s}{'A':>5s}")
    for name, m in table(result).items():
        print(f"{name:20s}{m['solved']:8.1%}{m['open']:7.1%}{m['unexplained']:7.1%}{m['wrong cause']:7.1%}{m['missed']:7.1%}{m['false alarm']:7.1%}"
              f"{m['cost']:7.2f}{m['minutes']:7.1f}{m['energy_kj']:7.1f}{m['interventions']:7.2f}{m['information']:7.2f}{m['entropy']:6.2f}{m['think_ms']:7.0f}{m['winding_max']:6.0f}{m['current_max']:5.1f}")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        show(json.load(open(f)))
