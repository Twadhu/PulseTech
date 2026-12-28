# MachinePulse industrial sensory research

## Scope

This branch is separate from the NeuroCore architecture branch owned by Kimi. It
develops reusable MachinePulse dataset, sensory, conventional, reservoir,
anomaly, and supervised-spiking experiments for later adaptation into custom
hardware-oriented NeuroCore mechanisms.

## CWRU data

CWRU NumPy archives are cached outside this Git repository at
`C:\Users\My PC\NeuroLab\datasets\CWRU`. The public mirror is attributed in
`Contents.md` and `README.md` of that cache.

The loader:

- reads drive-end (`DE`) or fan-end (`FE`) channels;
- preserves recording name, RPM/load, fault location, fault size, and window
  offset;
- uses 4096-sample windows and 2048-sample stride by default;
- supports train/test split by RPM/load and by held-out recordings;
- keeps every window from a recording in one side of the split.

## Representations

- time-domain moments and peak/crest/margin features;
- FFT band power;
- Hilbert-envelope spectral bands;
- Db4 wavelet approximation/detail energy;
- fused representation concatenating all of the above.

## Models

The benchmark initially compares nearest centroid, balanced logistic
regression, linear SVM, random forest, normal-only Isolation Forest, fixed
random spiking reservoir plus logistic readout, and a supervised LIF network
using snnTorch.

Spiking population and synapse counts are reported in the JSON. CPU is the
default local execution mode. Colab GPU can be used for longer multi-seed
supervised runs, while the local configuration remains a smoke test.

## Leakage rules

The main benchmark is load-disjoint: 1797/1772 RPM are training and 1750/1730
RPM are test. The implementation also exposes recording-disjoint splits. Feature
scaling and model fitting use training only. No window, RPM/load, or complete
recording is split across sides.

## Status

Implementation and unit validation are in progress. Checked-in P4 reports are not
used as the main CWRU result. Results are only valid for the public CWRU
dataset and split reported in the JSON.
