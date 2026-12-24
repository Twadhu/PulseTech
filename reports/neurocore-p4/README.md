# NeuroCore P4: controlled recovery and hardware feasibility

All adaptive outputs remain shadow diagnostics. Existing application safety and diagnostic mechanisms remain authoritative.

## Result

No P4 neural candidate passed the joint pilot acceptance screen: balanced accuracy had to exceed the baseline while both false alarms and missed faults remained no higher. Multi-seed expansion was therefore not justified. P4 reports a negative recovery result, not an intelligence improvement.

## One-factor ablations

Chronological 120-sample training/test subsets, one epoch, training seed 1 and test seed 11. Training contained 68 normal samples and 13 samples per fault class.

| Variant | Balanced accuracy | False alarms | Missed faults |
|---|---:|---:|---:|
| Application baseline | 56.923% | 36.765% | 28.846% |
| P3 full | 24.706% | 76.471% | 15.385% |
| No temporal history | 41.290% | 7.353% | 63.462% |
| Unsigned encoding | 23.529% | 82.353% | 7.692% |
| No self-recurrence | 24.706% | 76.471% | 15.385% |
| No lateral inhibition | 23.167% | 76.471% | 23.077% |
| Spike-count readout | 23.529% | 82.353% | 9.615% |
| Immediate STDP | 23.756% | 73.529% | 38.462% |
| Train every trial | 21.923% | 75.000% | 23.077% |

Temporal history was the largest independent accuracy regression, but removing it caused excessive missed faults. Recurrence and competitive-readout changes did not recover performance. The results also show that improving missed faults alone can hide a false-alarm collapse.

## Rejected local-error variants

NumPy feasibility pilots inspired by Nengo PES used presynaptic activity multiplied by postsynaptic error. These were not promoted into the NeuroCore runtime. The best multiclass pilot reached 62.4% balanced accuracy with 70.5% false alarms. The best hierarchical signed four-window model reached 51.3% balanced accuracy, 11% false alarms, and 38.75% missed faults. Baseline-first fusion reached 72.6% balanced accuracy but 42% false alarms, above its baseline. Broad gain/threshold tuning stopped after these joint failures.

## Established implementations

- **Brian2 2.10.1:** independent causal pair-STDP check potentiated from 0.5 to 0.507749; NeuroCore potentiated to 0.508187. This verifies direction, not numerical equivalence. Brian2 is an experiment-only reference (CeCILL 2.1).
- **Nengo 4.1.0 PES:** 150 LIF neurons trained on identical cached motor signatures; 0% diagnostic accuracy and 100% false alarms in the short pilot. Retained as a negative result, not a runtime dependency (GPLv2).
- **snnTorch, Lava, OpenWorm/c302:** no source copied and no P4 runtime dependency introduced. snnTorch remains a Colab candidate when PyTorch-scale experiments are justified; Lava has component-specific licensing; OpenWorm/c302 did not address the measured encoding/readout failure directly.

## Real CWRU pilot

The pilot used 12 kHz drive-end data, four non-overlapping one-second windows per recording, normal bearings and 0.007-inch inner-race, ball, and centered outer-race faults. Training used 1797/1772 RPM recordings; testing used separate 1750/1730 RPM recordings. Windows were never randomly split across recordings. Scaling was fitted on training data only.

| Model | Balanced accuracy | Normal false alarms | Faults missed as normal | Mean inference |
|---|---:|---:|---:|---:|
| Nearest centroid | 100% | 0% | 0% | not measured |
| NeuroCore P2 | 25% | 100% | 0% | 3.494 ms |
| NeuroCore P3 | 12.5% | 100% | 16.667% | 10.808 ms |

This is a 32-training/32-test-window laboratory pilot, not field validation or degradation prediction. Raw recordings and the third-party mirror are cached locally and excluded from Git. Attribution belongs to the CWRU Bearing Data Center; the NumPy conversion mirror is by Rigas et al.

## Fixed-point software feasibility

NeuroCore now includes independent integer contracts for CSR/CSC sparse connectivity, event queues, signed quantized weights, fixed-point LIF state, local pair-STDP, deterministic replay, state export, and resource estimation. No external neuromorphic runtime is wrapped.

The 64-neuron, 128-synapse, 200-tick recurrent benchmark used 3,848 bytes total versus 16,384 bytes for dense float32 weights. Quantized/float spike Jaccard agreement was 56.443%, with maximum final voltage drift of 15. Quantized execution was slower than the small NumPy/Python float reference in this pilot. These results demonstrate executable feasibility and substantial drift—not silicon readiness, timing, or energy efficiency.

## Reproduce

From `PulseTech`:

```bash
PYTHONPATH=src python -m machinepulse.neurocore_p4_ablation
PYTHONPATH=src python -m machinepulse.neurocore_p4_cwru  # requires local CWRU mirror
PYTHONPATH=src python -m machinepulse.neurocore_p4_nengo  # optional Nengo dependency
```

From `NeuroCore`:

```bash
PYTHONPATH=src python experiments/p4_brian2_verification.py  # optional Brian2 dependency
PYTHONPATH=src python experiments/p4_hardware_feasibility.py
```

## Next engineering gate

Redesign the sensory representation/readout using the real-data and simulation failures as requirements. A candidate must first pass leakage-safe, multi-seed joint metrics before adaptive compensation or hardware mapping is expanded. Quantization drift must also be reduced before treating fixed-point inference as behaviorally equivalent.
