# P5 original NeuroCore and MachinePulse research report

## Main hypothesis

A compact predictive multi-timescale memory learns normal physical transitions
and evaluates deviations through surprise. It does not learn fault-class labels
in source data. Event-triggered updates accept low-surprise normal transitions
only.

## Implemented mechanism

- Ridge normal-transition predictor;
- 95th-percentile normal residual threshold;
- short surprise residual;
- decayed long-memory error;
- event-triggered source-only updates;
- CWRU and Paderborn chronological transitions.

## Real-dataset results

### Paderborn held condition

Source: K001 normal files outside `N15_M07_F10`.
Target: `N15_M07_F10` with held normal and damage identities.

- Balanced accuracy: 98.3606%
- Fault recall: 100%
- Normal recall: 96.7213%
- Normal false alarms: 3.2787%
- Missed faults: 0%
- Event-triggered updates: 3585
- Residual threshold: 2.5983

This is a promising unlabeled normal-dynamics result on Paderborn. It still
requires leave-one-bearing and operating-condition replication.

### CWRU held RPM

Source: 1772/1797 normal recordings.
Target: 1730/1750 normal and fault recordings.

- Balanced accuracy: 50%
- Fault recall: 100%
- Normal recall: 0%
- Normal false alarms: 100%
- Missed faults: 0%
- Event-triggered updates: 174
- Residual threshold: 2.5363

This experiment shows why the current predictive representation does not
generalize across CWRU RPM domains. It is FAILED, not a successful
cross-machine result.

## Why this differs from P4

P4 trained direct fault/readout representations. P5 learns normal transitions
without fault labels and treats surprise as the candidate diagnostic signal.
This is a genuinely different hypothesis, although its current CWRU failure
prevents promotion.

## Alternative hypotheses

1. Event-triggered local updates showed 3585 accepted Paderborn transitions.
   This requires sparse synaptic write accounting and a false-update gate.
2. Sparse temporal reservoir remains experimental; the existing 50% SNN
   variant reached 88.919% CWRU but was not a normal-dynamics circuit.

## Negative conclusions

- A 95th-percentile residual is not sufficient across CWRU loads.
- Max(short residual, decayed long error) does not normalize RPM displacement.
- Paderborn damage separation can be strong when normal source is physically
  close; cross-dataset transfer remains unknown.
- The mechanism is not a RUL estimator.

## Next experiments

1. leave-one-Paderborn-bearing normal dynamics;
2. normalize operating condition and RPM before transition prediction;
3. compare surprise to anomaly baselines by precision-recall;
4. test recurrence and short-term latent state, not only one-step features;
5. train online under an explicit replay budget;
6. implement sparse event counters and fixed-point replay.

