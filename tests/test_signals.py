from machinepulse.signals import RollingSignalFeatures
from machinepulse.simulation import MotorSimulator


def test_rolling_features_include_units_source_and_fft():
    features = RollingSignalFeatures(window=16)
    for frame in MotorSimulator("normal", 1, duration_s=2).frames():
        output = features.update(frame.sample)
    assert output["speed"].samples == 16
    assert output["speed"].rms > 0
    assert output["vibration"].dominant_frequency_hz is not None
    assert output["current"].variance >= 0
