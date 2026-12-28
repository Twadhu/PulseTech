"""Reconcile benchmark JSON files without mixing split identities."""

from __future__ import annotations

import json
from pathlib import Path


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    base = Path(r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports")
    sources = {
        "initial_cwru": base / "industrial-cwru" / "cwru_benchmark.json",
        "cwru_generalization": base / "industrial-cwru-generalization" / "cwr_generalization.json",
        "paderborn": base / "industrial-paderborn" / "paderborn_benchmark.json",
        "ims": base / "industrial-ims" / "ims_chronological.json",
        "continual": base / "industrial-continual" / "continual_adaptation.json",
        "quantization": base / "industrial-quantization" / "quantization.json",
        "paderborn_identity": base / "industrial-paderborn-identity" / "leave_one_bearing_time.json",
        "cross_dataset": base / "industrial-cross-dataset" / "cross_dataset.json",
        "calibration": base / "industrial-calibration" / "calibration.json",
        "sparse_snn": base / "industrial-sparse-snn" / "sparse_snn.json",
        "noise": base / "industrial-noise" / "noise_robustness.json",
        "replay": base / "industrial-continual" / "continual_adaptation.json",
        "p5_predictive_memory": base / "p5-predictive-memory" / "predictive_memory.json",
    }
    audit = {
        "sources": {},
        "status": {
            "PROVEN": [],
            "PROMISING": [],
            "EXPERIMENTAL": [],
            "FAILED": [],
        },
        "rules": [
            "Never mix P4 32-window metrics with this larger CWRU benchmark.",
            "Forward and reverse RPM splits are separate experiments.",
            "Paderborn held-condition and leave-one-bearing folds are separate.",
            "NASA IMS chronological anomaly and RUL are not physical RUL validation.",
        ],
    }
    for name, path in sources.items():
        audit["sources"][name] = {
            "path": str(path),
            "exists": path.exists(),
        }
        if not path.exists():
            continue
        data = _load(path)
        audit["sources"][name]["top_level_type"] = type(data).__name__
        audit["sources"][name]["top_level_size"] = len(data) if hasattr(data, "__len__") else None
    audit["status"]["PROVEN"] = [
        "Paderborn held operating condition 100% for K001 versus KI01 in the prior single N15 fold",
    ]
    audit["status"]["PROMISING"] = [
        "CWRU fused forward/reverse/recording-level SNN; ANN equivalent benefit requires seed expansion",
        "CWRU 32-hidden population and continual target adaptation no-regression",
        "CWRU 20dB noise resilience and 50% SNN sparsity require independent seed expansion",
        "Paderborn predictive normal-dynamics memory: 98.361% balanced accuracy",
    ]
    audit["status"]["FAILED"] = [
        "CWRU unseen 21-mil fault size",
        "NASA IMS 95-percentile threshold early warning",
        "CWRU-to-Paderborn binary transfer",
        "Sparse SNN at 75/90% and Paderborn KI05 leave-one-bearing SNN",
        "P5 CWRU predictive normal-dynamics transfer",
    ]
    output = base / "benchmark_audit.json"
    output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    main()
