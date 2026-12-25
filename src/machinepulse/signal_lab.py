"""Independent analytical signal-processing validations."""

from __future__ import annotations

import numpy as np


def sine_spectrum(
    frequency_hz: float,
    *,
    sampling_hz: float,
    samples: int,
) -> tuple[float, float]:
    time = np.arange(samples) / sampling_hz
    signal = np.sin(2 * np.pi * frequency_hz * time)
    spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(samples, d=1 / sampling_hz)
    peak_frequency = float(frequencies[int(np.argmax(spectrum))])
    rms = float(np.sqrt(np.mean(signal**2)))
    return peak_frequency, rms


def windowed_rms(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    if len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("RMS requires finite non-empty samples")
    return float(np.sqrt(np.mean(x**2)))
