"""Small rolling windows shared by live Edge and deterministic experiments."""

from collections import deque

import numpy as np
from neurocore.signals import fft_features, mean, peak, rms, variance

from ..contracts import SIGNALS, MotorSample, SignalFeatures


def validate_sample(sample: MotorSample) -> tuple[str, ...]:
    return sample.validation_errors()


class RollingSignalFeatures:
    def __init__(self, window: int = 24) -> None:
        if not 4 <= window <= 512:
            raise ValueError("feature window must be in 4..512")
        self.window = int(window)
        self._history = {name: deque(maxlen=window) for name in SIGNALS}

    def reset(self) -> None:
        for history in self._history.values():
            history.clear()

    def update(self, sample: MotorSample) -> dict[str, SignalFeatures]:
        output: dict[str, SignalFeatures] = {}
        for name, history in self._history.items():
            value = sample.value(name)
            if value is not None and np.isfinite(value) and sample.signal_quality(name) > 0:
                history.append((sample.timestamp(name), value))
            if not history:
                continue
            times = np.array([row[0] for row in history])
            values = np.array([row[1] for row in history])
            if len(values) >= 2:
                centered_time = times - times.mean()
                roc = float(np.sum(centered_time * (values - values.mean())) / np.sum(centered_time**2))
            else:
                roc = 0.0
            dominant = None
            if name == "vibration" and len(values) >= 8:
                steps = np.diff(times)
                if np.all(steps > 0):
                    dominant = float(fft_features(values, 1.0 / float(np.median(steps)))["dominant_frequency_hz"])
            output[name] = SignalFeatures(mean(values), variance(values), rms(values), peak(values), roc, dominant, len(values))
        return output
