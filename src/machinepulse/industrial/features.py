"""Raw, spectral, envelope, and wavelet vibration representations."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy import signal


def time_features(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x - np.mean(x)
    rms = max(float(np.sqrt(np.mean(x * x))), 1e-12)
    peak = float(np.max(np.abs(x)))
    normalized = x / rms
    abs_x = np.abs(x)
    return np.array([
        np.log(rms + 1e-12),
        np.log(peak + 1e-12),
        np.log(float(np.mean(normalized**4)) + 1e-12),
        float(np.mean(normalized**3)),
        peak / rms,
        float(np.mean(abs_x**2) / max(float(np.mean(abs_x))**2, 1e-12)),
    ], dtype=np.float64)


def fft_features(x: np.ndarray, sample_rate: float = 12000.0, bands: int = 16) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    spectrum = np.abs(np.fft.rfft(signal.detrend(x)))
    power = spectrum**2
    frequencies = np.fft.rfftfreq(len(x), d=1 / sample_rate)
    nyquist = sample_rate / 2
    edges = np.linspace(0, nyquist, bands + 1)
    values = []
    for low, high in pairwise(edges):
        mask = (frequencies >= low) & (frequencies < high)
        values.append(float(np.mean(power[mask])) if np.any(mask) else 0.0)
    values = np.asarray(values)
    return np.log(values + 1e-12)


def envelope_features(x: np.ndarray, sample_rate: float = 12000.0, bands: int = 8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    analytic = signal.hilbert(x)
    envelope = np.abs(analytic)
    spectrum = np.abs(np.fft.rfft(envelope - envelope.mean()))
    frequencies = np.fft.rfftfreq(len(envelope), d=1 / sample_rate)
    nyquist = sample_rate / 2
    edges = np.linspace(0, nyquist, bands + 1)
    values = []
    for low, high in pairwise(edges):
        mask = (frequencies >= low) & (frequencies < high)
        values.append(float(np.mean(spectrum[mask]**2)) if np.any(mask) else 0.0)
    values = np.asarray(values)
    return np.log(values + 1e-12)


def wavelet_features(x: np.ndarray, wavelet: str = "db4", levels: int = 5) -> np.ndarray:
    import pywt

    coefficients = pywt.wavedec(np.asarray(x, dtype=np.float64), wavelet, level=levels)
    energies = []
    for coefficients_at_level in coefficients:
        energies.append(float(np.sqrt(np.mean(coefficients_at_level**2))))
    return np.log(np.asarray(energies) + 1e-12)


def fused_features(x: np.ndarray, sample_rate: float = 12000.0) -> np.ndarray:
    return np.concatenate([
        time_features(x),
        fft_features(x, sample_rate),
        envelope_features(x, sample_rate),
        wavelet_features(x),
    ])
