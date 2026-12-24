"""Paderborn Bearing Data Center loader for extracted MATLAB archives."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class PaderbornWindow:
    bearing_code: str
    operating_condition: str
    run_name: str
    channel: str
    start: int
    signal: np.ndarray


def bearing_code_label(code: str) -> str:
    if code.startswith("KI"):
        return "inner_race"
    if code.startswith("KA"):
        return "outer_race"
    if code.startswith("KB"):
        return "combined"
    if code.startswith("K"):
        return "normal"
    return "unknown"


def load_paderborn_windows(
    root: str | Path,
    *,
    channel: str = "vibration",
    window_samples: int = 4096,
    stride_samples: int = 2048,
) -> list[PaderbornWindow]:
    root = Path(root)
    windows: list[PaderbornWindow] = []
    for mat_path in sorted(root.rglob("*.mat")):
        code_match = re.search(r"(KI\d+|KA\d+|KB\d+|K\d+)", mat_path.stem)
        code = code_match.group(1) if code_match else mat_path.stem
        condition = mat_path.stem.split("_", 1)[0] if "_" in mat_path.stem else "unknown"
        mat = loadmat(mat_path)
        candidate_keys = [
            key for key in mat
            if not key.startswith("__") and (
                channel in key.lower() or "vibration" in key.lower() or "acc" in key.lower()
            )
        ]
        if not candidate_keys:
            continue
        signal = np.asarray(mat[candidate_keys[0]]).reshape(-1).astype(np.float64)
        for start in range(0, len(signal) - window_samples + 1, stride_samples):
            windows.append(PaderbornWindow(
                bearing_code=code,
                operating_condition=condition,
                run_name=mat_path.stem,
                channel=candidate_keys[0],
                start=start,
                signal=signal[start:start + window_samples].copy(),
            ))
    if not windows:
        raise ValueError(f"No Paderborn MATLAB records found under {root}")
    return windows
