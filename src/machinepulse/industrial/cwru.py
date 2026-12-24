"""Reusable CWRU Bearing Data Center NumPy-loader.

The loader preserves recording identity and operating condition metadata so
experiments can avoid mixing windows from the same recording or RPM/load across
training and test splits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FAULT_PATTERN = re.compile(
    r"^(?P<rpm>\d+)_"
    r"(?:"
    r"(?P<fault>B|IR|OR(?:@\d+)?)"
    r"_(?P<size>\d+)"
    r"|(?P<normal>Normal)"
    r")"
)


@dataclass(frozen=True)
class CWRUWindow:
    recording: str
    rpm: str
    fault_size_mil: int | None
    fault_location: str
    channel: str
    start: int
    signal: np.ndarray


def parse_recording_name(path: Path) -> tuple[str, str, int | None, str]:
    name = path.stem
    match = re.match(r"^(\d+)_", name)
    rpm = match.group(1) if match else "unknown"
    if name.endswith("_Normal"):
        return rpm, "normal", None, "none"
    if "_IR_" in name:
        size = int(re.search(r"_IR_(\d+)_", name).group(1))
        return rpm, "inner_race", size, "inner"
    if "_B_" in name:
        size = int(re.search(r"_B_(\d+)_", name).group(1))
        return rpm, "ball", size, "ball"
    if "_OR@" in name:
        size = int(re.search(r"_OR@\d+_(\d+)_", name).group(1))
        return rpm, "outer_race", size, "outer"
    raise ValueError(f"Unsupported CWRU recording name: {name}")


def load_cwru_windows(
    root: str | Path,
    *,
    channel: str = "DE",
    fault_sizes: tuple[int, ...] = (7, 14, 21),
    window_samples: int = 4096,
    stride_samples: int = 2048,
) -> list[CWRUWindow]:
    root = Path(root)
    data_root = root / "Data"
    if not data_root.exists():
        data_root = root
    windows: list[CWRUWindow] = []
    for archive in sorted(data_root.rglob("*.npz")):
        if not archive.stem.endswith("_DE12") and not archive.stem.endswith("_Normal"):
            continue
        rpm, label, size, location = parse_recording_name(archive)
        if label != "normal" and size not in fault_sizes:
            continue
        with np.load(archive, allow_pickle=False) as recording:
            if channel not in recording:
                continue
            signal = recording[channel].reshape(-1).astype(np.float64)
        for start in range(0, len(signal) - window_samples + 1, stride_samples):
            windows.append(
                CWRUWindow(
                    recording=archive.stem,
                    rpm=rpm,
                    fault_size_mil=size,
                    fault_location=location,
                    channel=channel,
                    start=start,
                    signal=signal[start:start + window_samples].copy(),
                )
            )
    if not windows:
        raise ValueError(f"No CWRU {channel} recordings found under {root}")
    return windows


def load_disjoint_split(
    windows: list[CWRUWindow],
    *,
    train_rpm: set[str] | tuple[str, ...],
) -> tuple[list[CWRUWindow], list[CWRUWindow]]:
    train = set(train_rpm)
    return (
        [window for window in windows if window.rpm in train],
        [window for window in windows if window.rpm not in train],
    )
