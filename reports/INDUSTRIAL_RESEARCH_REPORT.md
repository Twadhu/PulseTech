# MachinePulse independent industrial research report

## Purpose

This report summarizes the independent MachinePulse sensory and neural research
branch. It is not a claim of certified fault diagnosis or physical-hardware
readiness.

## Dataset

CWRU public NumPy mirror commit `b1179d28761048530daa4f04a5c1659eff529499`,
drive-end 12 kHz recordings, 4096-sample windows and 2048-sample stride. The
initial main split is load-disjoint:

- training: 1772 and 1797 RPM;
- test: 1730 and 1750 RPM;
- 1861 training windows and 1980 test windows;
- four classes: normal, inner-race, ball, and outer-race;
- 0.007-inch and 0.014-inch fault sizes are included by the loader in the
  broad fault-size run.

The split keeps complete recordings and all windows from a recording on one
side only. CWRU is a seeded laboratory bearing dataset, not field degradation
data.

## Implemented methods

- reusable CWRU loader with recording and RPM/load metadata;
- time, FFT, Hilbert envelope, Db4 wavelet, and fused representations;
- nearest centroid, balanced logistic regression, linear SVM, and random forest;
- normal-only Isolation Forest binary anomaly model;
- fixed 256-neuron spiking reservoir with conventional logistic readout;
- supervised 64-hidden-neuron snnTorch LIF network;
- multiple-seed, confusion-matrix, balanced-accuracy, false-alarm,
  missed-fault, and latency reporting;
- Colab notebook acquisition and benchmark skeleton;
- external dataset acquisition for CWRU, Paderborn, and NASA IMS.

## Initial three-seed CWRU result

The time-domain representation produced these balanced accuracies:

| Seed | Random forest | Reservoir | Supervised SNN |
|---:|---:|---:|---:|
| 1 | 88.708% | 89.194% | 89.456% |
| 7 | 89.864% | 88.989% | 88.691% |
| 42 | 88.360% | 89.399% | 88.012% |

The fused time/FFT/envelope/wavelet representation produced:

| Seed | Nearest centroid | Logistic | Linear SVM | Random forest | Reservoir | Supervised SNN |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84.920% | 94.126% | 93.911% | 95.845% | 92.043% | 99.785% |
| 7 | 84.920% | 94.126% | 93.911% | 95.702% | 97.923% | 99.499% |
| 42 | 84.920% | 94.126% | 93.911% | 96.203% | 94.341% | 99.897% |

Across fused SNN seeds, normal false alarms and missed faults were 0.0%.
The supervised 64-hidden-neuron SNN used 68 populations (64 hidden plus 4
output), 2560 input-to-hidden plus hidden-to-output synapses, and 8 timesteps
for the reported configuration.

The first seed time result also showed:

- linear SVM: 86.293%;
- logistic regression: 83.762%;
- nearest centroid: 78.880%;
- supervised SNN missed-fault and normal false-alarm results are available in
  the benchmark JSON.

## Dataset acquisition status

- CWRU: cached outside Git from mirror commit
  `b1179d28761048530daa4f04a5c1659eff529499`; 161 NumPy archives.
- Paderborn: `K001.rar` and `KI01.rar` cached outside Git. Published MD5
  verification passed for both: `af6dc58283d356cd438e7738a2d525b8` and
  `03429a4ab5e3768b7395d1654e55bead`.
- NASA IMS: official 1.061902801 GB archive verified outside Git. SHA-256:
  `6CB42C263B0281C725ABF99F4B9FCF49915C949F31DBD2333877DC2E06CE9EC2`;
  ZIP listing succeeded and contains `1st_test.rar`, `2nd_test.rar`,
  `3rd_test.rar`, and the NASA IMS README PDF.

These are promising relative to the P4 nearest-centroid 100% small-window
history and P4 neural failures, but CWRU is a different split and the larger
dataset should not be accepted without the full recording-disjoint result,
fused representation, and multi-seed confidence report.

## CWRU generalization and spiking isolation

The forward load split produced 94.143% logistic, 98.998% equivalent ANN,
and 99.143% SNN balanced accuracy. The reversed load split produced 97.455%
logistic, 94.397% ANN, and 98.132% SNN, giving the strongest observed SNN
advantage on operating-condition reversal.

At recording level, logistic, equivalent ANN, and SNN produced 90.651%,
90.979%, and 91.297% balanced accuracy. The unseen 21-mil fault-size split
remained difficult: logistic 43.534%, ANN 51.078%, and SNN 54.095%. No missed
fault or normal false-alarm improvement is accepted for this negative gate.

Feature ablation showed envelope features at 98.153% SNN balanced accuracy,
FFT at 92.143%, time at 88.750%, wavelet at 87.764%, and fused at 99.143%.
Population scaling was 99.143% at 64 hidden, 100.0% at 32, 91.714% at 16,
and 86.356% at 8 with zero normal false alarms and missed faults for each
reported split.

## Paderborn real-bearing result

A condition-disjoint Paderborn experiment held out `N15_M07_F10`, trained on
`N09_M07_F10`, `N15_M01_F10`, and `N15_M07_F04`, and compared physical healthy
`K001` against real inner-race damage `KI01` with 7445 training and 2480 test
windows. Balanced logistic, random forest, and 32-hidden-neuron SNN all reached
100% balanced accuracy, 0% normal false alarms, and 0% missed faults.

This is strong evidence for the selected Paderborn split, not a guarantee of
cross-bearing, cross-dataset, or field generalization. The result will remain
secondary until unseen operating conditions and additional bearing codes are
evaluated.

## NASA IMS chronological result

The second IMS run produced 984 chronological records. Isolation Forest was fit
only on the first 196 records, and the 95th-percentile normal training threshold
was used. The mean anomaly score rose from 0.4461 in the first half to 0.6621 in
the second half, but a threshold crossing occurred at index 0 and therefore did
not establish early warning. The direct RUL output is a normalized chronological
proxy, not a physical remaining-life estimate.

This is a negative early-warning gate: the run demonstrates a degradation trend
but not a calibrated onset time or predictive RUL model. Longer chronological
validation, bearing-specific failure labels, survival/censoring methods, and
held-out runs are required before promotion.

## Continual adaptation and quantization

A 20%-target adaptation shadow experiment on CWRU retained 100% balanced
accuracy for both the source-only SNN and source-plus-target-adapted SNN.
This is no-regression evidence on two RPM groups, not proof of unseen-machine
continual learning. Catastrophic forgetting, replay, and physical transfer
must be evaluated on Paderborn and future machine datasets.

An equivalent 1316-parameter ANN dynamic-int8 experiment measured 96.839%
float balanced accuracy and 97.126% quantized balanced accuracy, with zero
normal false alarms and missed faults. Weight memory estimates drop from
5264 bytes float32 to 1316 bytes int8 (25% of float weight bytes). This validates
the conventional ANN quantization toolchain only; it is not a claim about
spiking hardware execution.

## Leakage audit

- CWRU scaler/model fitting is performed on training RPM or recording partitions only.
- Paderborn held operating condition is excluded before feature fitting and model fitting.
- IMS Isolation Forest fitting uses only the declared first 196 chronological records.
- Complete CWRU/Paderborn recordings remain in one side of the split.
- Feature extraction does not read test-side labels or statistics.
- Windowing occurs before model fitting and is not used to randomly split adjacent windows.
- Remaining unresolved item: Paderborn and NASA cross-run/machine confirmation in later experiments.

## Next findings gate

A mechanism is retained only if it has:

- higher balanced accuracy than conventional baselines across seeds;
- no higher normal false alarms;
- no higher missed-fault rate;
- consistent behavior in a recording-disjoint/fault-size split;
- a report of population and synapse counts;
- latency and resource estimates.

The branch must remain separate from Kimi's NeuroCore core branch. Successful
Mechanisms will be summarized for adaptation rather than copied into the core
architecture.
