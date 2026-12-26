"""Assemble continual_learning_results.json from the stored result files."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
load = lambda n: json.loads((R / n).read_text())  # noqa: E731


def change(new, old):
    return (new - old) / old


def targets(ep, life):
    f, c = ep["frozen"], ep["closure"]
    s = lambda m, n, k: ep[m]["scenarios"][n][k]  # noqa: E731
    gradual = ("resistance_gradual", "friction_gradual")
    mean = lambda m: sum(s(m, n, "missed") for n in gradual) / 2  # noqa: E731
    lat = "median_latency_s"
    a = life["closure"]
    rows = {
        "healthy_false_alarms_below_5pct": (max(c["false_alarm"], a["healthy_false_alarm"]), lambda v: v < 0.05),
        "missed_below_40pct_episodes": (c["missed"], lambda v: v < 0.40),
        "gradual_misses_reduced_25pct": (change(mean("closure"), mean("frozen")), lambda v: v <= -0.25),
        "cooling_latency_reduced_25pct_matched": (change(s("closure", "cooling_abrupt", lat), s("frozen", "cooling_abrupt", lat)),
                                                  lambda v: v <= -0.25),
        "cooling_latency_at_most_357s": (s("closure", "cooling_abrupt", lat), lambda v: v <= 357),
        "exact_verdicts_preserved": (c["verdicts"]["exact"] - f["verdicts"]["exact"], lambda v: v >= 0),
        "wrong_verdicts_not_increased": (c["verdicts"]["wrong"] - f["verdicts"]["wrong"], lambda v: v <= 0),
        "assimilation_below_5pct_gradual_with_returns": (max(a["B_friction"]["assimilation_ratio"][0],
                                                             a["B_cooling"]["assimilation_ratio"][1]), lambda v: v < 0.05),
    }
    return {k: {"value": v, "met": bool(t(v))} for k, (v, t) in rows.items()}


def main():
    ep, life, mis = load("episodes_heldout.json"), load("lifetime_heldout.json"), load("lifetime_mismatch.json")
    first_ep, first_life = load("round1_episodes_heldout.json"), load("round1_lifetime_heldout.json")
    config = json.loads((ROOT / "configs/closure.json").read_text())
    strip = lambda t: {m: {k: v for k, v in q.items()} for m, q in t.items()}  # noqa: E731
    out = {
        "study": "NeuroCore: Continual Learning Without Fault Assimilation",
        "decision": "Partial advance",
        "evidence": "simulation only",
        "configuration": config,
        "seeds": {"development": config["development_seeds"], "heldout_round_1_spent": first_ep["seeds"],
                  "heldout_round_2": ep["seeds"], "model_mismatch": mis["seeds"], "machines_per_seed": 5},
        "metric_definitions": {
            "assimilation_ratio": "RMS over visited contexts of (healthy reference of the faulty twin - of its healthy twin), "
                                  "divided by the true log fault. Order: friction, cooling.",
            "assimilation_signed": "Same, mean with sign.",
            "contamination_final": "Numerator of the assimilation ratio at the end of life, in log units.",
            "peak_ratio": "Largest assimilation ratio after any session, relative to the fault present then.",
            "adaptation_error": "RMS log error of the learned healthy friction and cooling in the second half of each session.",
            "arrival_by_session": "Same error in the first quarter of each session; on a return visit this is retention error.",
            "safe_learning_coverage": "Share of visits displaced beyond the frozen tolerance where the reference ends within "
                                      "that tolerance and false alarms stay below 5%. A learner that never learns scores 0.",
            "recovery_s": "Time from verified repair to the last false alarm before the next fault.",
            "missed": "Share of faulty samples without an alarm. Abstentions count as missed.",
            "median_latency_s": "Onset to first alarm; an undetected event counts as the whole remaining episode.",
            "verdicts": "At the end of the episode: exact, true cause within the ambiguity set, wrong, undecided.",
        },
        "targets": targets(ep["summary"], life["summary"]),
        "matched_episodes": strip(ep["summary"]),
        "lifetime_studies": life["summary"],
        "model_mismatch": mis["summary"],
        "heldout_round_1": {"status": "Spent. Lifetime results are valid. The episode results are not a matched comparison: machines "
                                      "were commissioned under different physics from the episodes. Kept for the record.",
                            "episodes_invalid_physics_mismatch": first_ep["summary"], "lifetime_studies": first_life["summary"]},
        "theory_checks": load("theory.json"),
        "resources_precision_limits": load("analysis.json"),
        "development": load("development_choices.json"),
        "previous_study_stored_results": {
            "source": "research_results.json of the first study, not rerun",
            "oscillator_novel_false_alarm": 0.001, "oscillator_primary_miss": 0.218, "motor_missed": 0.174,
            "motor_false_alarm": 0.0, "motor_verdicts": {"exact": 443, "in_ambiguity_set": 152, "wrong": 3, "undecided": 2},
            "neurocore_predictive_memory_motor_missed": 0.97,
        },
        "not_run": ["NeuroCore predictive memory as a lifetime baseline (stored result cited)", "Oscillator benchmark",
                    "Any physical hardware", "Fixed-point or integer implementation",
                    "Mismatch run on seeds 51011-51014 was stopped unread when the verdict rule changed",
                    "A first start of the episode run on seeds 60011-60018 was stopped unread when the physics mismatch was found"],
    }
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "continual_learning_results.json"
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["targets"], indent=1))


if __name__ == "__main__":
    main()
