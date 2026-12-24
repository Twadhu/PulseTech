import numpy as np

from machinepulse.industrial.cwru import parse_recording_name
from machinepulse.industrial.features import (
    envelope_features,
    fft_features,
    fused_features,
    time_features,
    wavelet_features,
)


def test_parse_recording_name():
    from pathlib import Path

    assert parse_recording_name(Path("1797_Normal.npz")) == ("1797", "normal", None, "none")
    assert parse_recording_name(Path("1797_IR_7_DE12.npz")) == ("1797", "inner_race", 7, "inner")
    assert parse_recording_name(Path("1730_OR@6_14_DE12.npz")) == ("1730", "outer_race", 14, "outer")


def test_feature_representations_are_finite():
    rng = np.random.default_rng(7)
    x = rng.normal(size=4096)
    representations = [
        time_features(x),
        fft_features(x),
        envelope_features(x),
        wavelet_features(x),
        fused_features(x),
    ]
    assert all(feature.shape[0] > 0 for feature in representations)
    assert all(np.isfinite(feature).all() for feature in representations)
