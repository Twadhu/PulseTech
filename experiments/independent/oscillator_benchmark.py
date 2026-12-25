"""Matched-information comparison on the P8.2/P8.3 benchmark (published and load-corrected)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from machinepulse.anchored.oscillator_monitor import OscillatorMonitor, Settings
from machinepulse.industrial.p8_2_information import (
    PARAMETERS,
    calibrate_reference,
    fit_identified,
    make_expanded,
    make_splits,
)
from machinepulse.industrial.p8_3_diagnosis import (
    evaluate_d,
    evaluate_profile,
    parameter_metrics,
    profile_metrics,
)
from machinepulse.industrial.p8_benchmark import trace_candidate
from machinepulse.industrial.p8_candidates import build_p8_models

CAUSE = {"deviation": {"spring_degradation"}, "gradual_deviation": {"spring_degradation"},
         "sensor_bias": {"position_sensor"}, "sensor_drift": {"velocity_sensor"},
         "combined_disturbance": {"spring_degradation", "position_sensor"}}


def anchored_metrics(monitor, episodes, scenario, threshold):
    scored, named, outcome = {}, Counter(), Counter()
    for episode, result in zip(episodes, monitor.score(episodes)):
        rows = []
        for t in range(3, len(episode.observations)):
            alarm = bool(result["statistic"][t] > threshold)
            rows.append({"alarm": alarm, "deviation": bool(episode.deviation[t]), "index": t,
                         "abstain": False, "diagnosis": "alarm" if alarm else "no_alarm"})
        scored[episode.session_id] = rows
        # Isolation is judged once per episode, at the end of the record.
        final = monitor.diagnose(result["mean"][len(episode.observations) - 1],
                                 result["cov"][len(episode.observations) - 1])
        outcome[final.status] += 1
        if scenario in CAUSE and final.candidates:
            sets = [set(c) for c in final.candidates]
            named["exact" if sets == [CAUSE[scenario]] else
                  "in_ambiguity_set" if CAUSE[scenario] in sets else "wrong"] += 1
    metrics = profile_metrics(scored)
    metrics["final_status"] = dict(outcome)
    metrics["isolation"] = dict(named)
    return metrics


def neurocore_metrics(splits, targets):
    """Original conservative NeuroCore on the *same* episodes (it ignores load/reference)."""
    model = build_p8_models()["p8_aux_conservative"]
    model.fit_shared(splits["train"])
    model.fit_adapters(splits["train"])
    model.calibrate(splits["calibration"])
    for episode in splits["unseen"]:
        trace_candidate(model, episode, learn=True)
    out = {}
    for scenario, episodes in targets.items():
        scored = {e.session_id: [
            {**row, "abstain": row["abstain"], "diagnosis": "alarm" if row["alarm"] else "none"}
            for row in trace_candidate(model, e) if row["index"] >= 3] for e in episodes}
        out[scenario] = profile_metrics(scored)
    return out


def blind(episodes):
    """Remove the load and reference sensors: NeuroCore's own information budget."""
    return [replace(e, load_health=np.zeros_like(e.load_health),
                    reference_health=np.zeros_like(e.reference_health)) for e in episodes]


def run_seed(job):
    seed, corrected, settings = job
    splits = make_splits(seed, 128, corrected)
    expanded = make_expanded(seed, 128)
    offset = calibrate_reference(splits)
    for episodes in expanded.values():
        for episode in episodes:
            episode.reference -= offset
    healthy = [*splits["train"], *splits["unseen"]]
    targets = {"novel": splits["novel"], "deviation": splits["deviation"], **expanded}
    models, diagnostics = fit_identified(healthy)
    monitor = OscillatorMonitor(settings).commission(healthy)
    observer = OscillatorMonitor(settings).commission(blind(healthy))
    truth = {k: np.array(v[:4]) for k, v in PARAMETERS.items()}
    scale = np.array([1.0, 1.0, 0.2, 1.0])
    error = [(m["base"] - truth[k]) / scale for k, m in monitor.machines.items()]
    return {
        "seed": seed,
        "metrics": {
            "neurocore": neurocore_metrics(splits, targets),
            "anchored_observation_only": {
                k: anchored_metrics(observer, blind(v), k, settings.threshold) for k, v in targets.items()},
            "P8_2_D": evaluate_d(splits["calibration"], targets, models),
            "P8_3_profile": evaluate_profile(splits["calibration"], targets, models)[0],
            "anchored": {k: anchored_metrics(monitor, v, k, settings.threshold) for k, v in targets.items()},
        },
        "identification": {
            "one_step_rmse": parameter_metrics(models, diagnostics)["normalized_parameter_rmse"],
            "one_step_correct_delays": sum(models[k].delay == PARAMETERS[k][4] for k in models),
            "trajectory_rmse": float(np.sqrt(np.mean(np.square(error)))),
            "trajectory_correct_delays": sum(m["delay"] == PARAMETERS[k][4] for k, m in monitor.machines.items()),
        },
    }


def aggregate(results):
    out = {}
    for name in results[0]["metrics"]:
        out[name] = {}
        for scenario in results[0]["metrics"][name]:
            out[name][scenario] = {}
            for metric in ("false_alarm", "missed", "event_miss", "mean_detection_latency_samples"):
                values = [r["metrics"][name][scenario].get(metric) for r in results]
                values = np.array([v for v in values if v is not None], dtype=float)
                if len(values):
                    out[name][scenario][metric] = {
                        "mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
                        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--loads", choices=("published", "corrected", "both"), default="both")
    parser.add_argument("--law-mismatch", type=float, default=0.0,
                        help="randomly mis-state each assumed load/cubic/brake constant by +-this fraction")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    settings = Settings()
    if args.law_mismatch:
        signs = np.random.default_rng(2027).choice([-1, 1], (len(args.seeds.split(",")), 6))
    report = {"schema": "independent.oscillator-benchmark", "settings": dict(vars(settings)),
              "law_mismatch": args.law_mismatch, "protocols": {}}
    for protocol in ("published", "corrected"):
        if args.loads not in (protocol, "both"):
            continue
        jobs = [(int(s), protocol == "corrected", settings if not args.law_mismatch else replace(
            settings, law=tuple(np.array(settings.law) * (1 + args.law_mismatch * signs[k]))))
            for k, s in enumerate(args.seeds.split(","))]
        with Pool() as pool:
            results = pool.map(run_seed, jobs)
        report["protocols"][protocol] = {"results": results, "aggregate": aggregate(results)}
        print("==", protocol, {k: round(float(np.mean([r["identification"][k] for r in results])), 3)
                               for k in results[0]["identification"]})
        for name, scenarios in report["protocols"][protocol]["aggregate"].items():
            print(f"{name:26s}", " ".join(
                f"{s[:9]}:" + "/".join(f"{scenarios[s][m]['mean']:.3f}" if m in scenarios[s] else "-"
                                       for m in ("false_alarm", "missed")) for s in scenarios))
        total = Counter()
        for r in results:
            for s, m in r["metrics"]["anchored"].items():
                for k, v in m["isolation"].items():
                    total[f"{s}:{k}"] += v
        print("isolation", dict(total))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
