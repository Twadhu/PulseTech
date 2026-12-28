# NeuroCore industrial sensory integration specification

## Purpose

Define a research interface for adapting successful independent industrial
sensory mechanisms into NeuroCore. This specification does not authorize code
changes in NeuroCore and does not promote a mechanism until leakage-safe
multi-dataset evidence passes.

## Proven sensory representation

The fused CWRU representation concatenates:

- six time-domain magnitude/shape features;
- sixteen FFT band-power features;
- eight Hilbert-envelope band-power features;
- six Db4 wavelet detail/approximation energy features.

Paderborn evidence also supported fused representation, while IMS results remain
negative for early-warning thresholding.

## Neural mechanism candidates

### Candidate A: supervised feature-LIF readout

- input: standardized sensory feature vector;
- hidden: configurable LIF population;
- output: fault class populations;
- timestep: 8 in the initial experiment;
- resource report: populations and dense input/readout synapse counts;
- status: promising on CWRU fused and Paderborn condition-disjoint data.

### Candidate B: fixed spiking reservoir

- fixed random projection into a tanh/spike reservoir;
- conventional readout;
- status: promising CWRU but not yet stronger than the top ANN/SNN.

### Candidate C: normal-behavior anomaly circuit

- train only on verified normal windows;
- output anomaly score and confidence;
- status: CWRU usable; NASA IMS trend positive but no calibrated early warning.

## Interfaces

```python
IndustrialSensoryFrame(
    entity_id,
    machine_id,
    sensor_id,
    operating_condition,
    timestamp_ns,
    raw_window,
)

IndustrialSensoryVector(
    time_features,
    fft_features,
    envelope_features,
    wavelet_features,
)

IndustrialFaultEvidence(
    label,
    confidence,
    anomaly_score,
    model_id,
    split_id,
    population_count,
    synapse_count,
)
```

All frame and vector values must include provenance. Normalization parameters
must be stored per fitted training partition and applied to inference only.
Test recordings must never contribute fit statistics.

## Current evidence

- CWRU load-forward: 99.143% SNN versus 98.998% equivalent ANN.
- CWRU load-reverse: 98.132% SNN versus 94.397% equivalent ANN.
- CWRU recording-level: 91.297% SNN versus 90.979% equivalent ANN.
- CWRU unseen 21-mil fault size: 54.095% SNN, 51.078% ANN, not promotable.
- Paderborn condition-disjoint healthy/real inner-race: 100% SNN, logistic,
  and random forest.
- Envelope features alone reached 98.153% SNN, with fused representation 99.143%.
- The 32-hidden population reached 100.0% on the reported load-forward split.
  The 8-hidden population fell to 86.356%.
- NASA IMS showed a degradation trend but no validated early-warning threshold.
- CWRU 20% target adaptation retained 100.0% for source and adapted shadow SNN.
- Dynamic int8 conventional ANN retained/raised balanced accuracy and estimated
  parameter weight memory at 25% of float32.

## Adaptation gates

1. balanced accuracy gain over conventional ANN across independent seeds;
2. no regression in normal false alarms or missed faults;
3. recording/load/bearing-disjoint validation;
4. stable small-population behavior;
5. quantized float/SNN disagreement below a declared threshold;
6. memory, synapse, latency, and population estimates;
7. continual adaptation is shadow-only until previously unseen machines pass.

## Kimi collaboration boundary

The MachinePulse lab provides evidence and reusable sensory adapters. Kimi owns
the NeuroCore core runtime and architecture. Any promotion requires a separate
implementation PR and explicit NeuroCore interface review.
