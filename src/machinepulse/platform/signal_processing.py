"""Traceable P8 signal-processing primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProcessedFeatures:
    rms: float
    peak: float
    crest_factor: float
    kurtosis: float
    mean: float
    trend: float
    dominant_frequency_hz: float | None
    spectral_energy: float
    source_signature: str


def process_window(
    values: np.ndarray,
    *,
    sampling_hz: float,
    source_signature: str,
) -> ProcessedFeatures:
    x = np.asarray(values, dtype=float).reshape(-1)
    if len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError("signal window requires at least two finite samples")
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    crest = peak / max(rms, 1e-12)
    standardized = (x - x.mean()) / max(float(x.std()), 1e-12)
    kurtosis = float(np.mean(standardized**4))
    mean = float(x.mean())
    trend = float(np.polyfit(np.arange(len(x), dtype=float), x, 1)[0])
    spectrum = np.abs(np.fft.rfft(x - x.mean()))
    frequencies = np.fft.rfftfreq(len(x), d=1 / sampling_hz)
    dominant = (
        float(frequencies[int(np.argmax(spectrum))])
        if len(spectrum) and np.any(spectrum)
        else None
    )
    spectral_energy = float(np.sum(spectrum**2))
    return ProcessedFeatures(
        rms=rms,
        peak=peak,
        crest_factor=crest,
        kurtosis=kurtosis,
        mean=mean,
        trend=trend,
        dominant_frequency_hz=dominant,
        spectral_energy=spectral_energy,
        source_signature=source_signature,
    )
