"""NASA IMS run-to-failure loader for extracted text archives."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class IMSWindow:
    dataset: str
    test: str
    channel: int
    file_name: str
    start: int
    signal: np.ndarray


def load_ims_windows(
    root: str | Path,
    *,
    test: str = "1st_test",
    channel: int = 0,
    window_samples: int = 4096,
    stride_samples: int = 2048,
    max_files: int | None = None,
) -> list[IMSWindow]:
    root = Path(root)
    test_root = root
    if (root / test).exists():
        test_root = root / test
    candidates = sorted(path for path in test_root.rglob("*") if path.is_file() and not path.name.startswith("."))
    if max_files is not None:
        candidates = candidates[:max_files]
    windows: list[IMSWindow] = []
    for path in candidates:
        try:
            values = np.loadtxt(path, dtype=np.float64)
        except (OSError, ValueError):
            continue
        values = np.asarray(values)
        if values.ndim == 1:
            signal = values
        else:
            if channel >= values.shape[1]:
                continue
            signal = values[:, channel]
        for start in range(0, len(signal) - window_samples + 1, stride_samples):
            windows.append(IMSWindow(
                dataset="NASA_IMS",
                test=test,
                channel=channel,
                file_name=path.name,
                start=start,
                signal=signal[start:start + window_samples].copy(),
            ))
    if not windows:
        raise ValueError(f"No readable NASA IMS text records found under {root}")
    return windows
