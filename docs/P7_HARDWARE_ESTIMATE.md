# P7 hardware/resource estimate

## Measurement boundary

The implementation is float64 NumPy. The figures below are analytic array sizes and arithmetic counts, not silicon measurements. Host Python latency is reported separately in the benchmark JSON. **Energy is `not_measured`.** No Loihi, FPGA, MCU, analog circuit, or physical power measurement was available or performed.

## Reference configuration

The synthetic configuration has two observation channels, two action channels, three action taps, and 15 features. `EventPredictiveMemory.resource_report()` counts live NumPy array payload bytes; Python objects, dictionaries, allocator overhead, code size, and JSON checkpoint expansion are excluded.

| Primitive | Persistent state | Transient state | Arithmetic/update schedule | Current precision | MCU/FPGA difficulty |
|---|---:|---:|---|---|---|
| Shared readout | 15×2 weights = 240 B | — | 30 MAC per observation when combined with an adapter | float64; Q16.16 candidate | Easy; regular matrix–vector operation |
| Entity/context adapter | 240 B + 16 B variance per adapter | — | Included in prediction; residual update only on events | float64; bounded Q16.16 candidate | Easy storage; update division is moderate |
| Shared residual variance | 16 B | — | Per-channel scale for transferred surprise | float64; unsigned fixed point possible | Easy |
| Fast/medium/slow state | — | 3×2 values = 48 B per session | Approximately 12 MAC plus writes every observation | float64; Q16.16 candidate | Easy; three independent EMAs |
| Nonlinear fast feature | — | No additional array | Two tanh evaluations per observation | float64; LUT/polynomial candidate | Moderate on MCU; small LUT on FPGA |
| Delayed action ring | — | 3×2 values = 48 B per session | Six writes/shifts per observation | Same as normalized action | Easy |
| Dropout streak | — | Two int64 = 16 B per session | Increment/reset per observation | int64; uint16 sufficient with saturation | Easy |
| Prediction variance/surprise | Adapter variance above | Temporary scalars | O(D) multiplies, divisions, and square roots per observation | float64; reciprocal/sqrt approximation candidate | Moderate; can be computed on the slow pathway |
| Event-gated NLMS | Uses readout arrays | Feature norm and update temporaries | 30 outer-product MAC, 15-norm MAC, leakage and norm clipping per triggered update | float64; 64-bit accumulator recommended | Moderate because of division and clipping |
| Checkpoint | All arrays and counters | Serialization buffer | Only on explicit checkpoint request | JSON research format | Not a compact firmware storage format |

## Memory formulas and observed benchmark size

For float64, two channels, and three two-channel action taps:

- Shared state: **256 B**, including shared variance.
- Each entity/context adapter: **256 B**, including residual variance.
- Each session: **112 B**, including temporal state, action history, and dropout streak.
- Total payload: `256 + 256 × number_of_adapters + 112 × number_of_sessions` bytes.

The completed synthetic model had ten adapters and 29 evaluation/training sessions at the final report point: **2,816 B persistent + 3,248 B transient = 6,064 B array payload**. A float32 or 32-bit fixed-point implementation approximately halves numerical array payload, before changing integer streak widths or metadata. This is an estimate, not a measured firmware footprint.

For comparison, the conventional NLMS control uses the same readout sizes but updates on almost every eligible observation. RLS additionally stores an `F×F` covariance for the shared model and each adapter. The benchmark resource JSON reports each model's actual allocated arrays; unused RLS covariance is excluded from NLMS.

## Operation and scheduling budget

Prediction is the fast pathway: 30 readout MAC, 30 shared/adapter additions, two tanh evaluations, three two-channel EMA updates, and small health/variance logic per observation. Learning is the slower pathway: one 15×2 outer product, feature norm, leakage, and weight-norm clipping only when triggered.

In the final completed runs, P7 triggered on 32.20% of eligible synthetic adaptation observations (mean across seeds 1, 7, and 42), 32.20% of CWRU normal-adaptation observations, and 35.48% of Paderborn normal-adaptation observations. These are observed update rates, not clock-cycle or energy measurements.

A deterministic MCU schedule can calculate prediction and fast state every observation, then perform at most one NLMS update. No dynamic allocation is needed after the maximum adapter/session budget is reserved. A small FPGA could parallelize the 30 prediction MAC operations and use a tanh lookup table; this is optional and unjustified until MCU timing is measured.

## Fixed-point implementation contract

A candidate first implementation is Q16.16 for normalized observations, features, weights, and variance, with 64-bit accumulators for dot products and outer products. Weight columns are bounded to 25 in the float implementation, so Q16.16 has adequate signed range; squared accumulations still require explicit headroom analysis. Dropout counters can saturate at uint16.

Before claiming fixed-point equivalence, a later experiment must measure:

1. Maximum absolute/relative prediction error against float64 checkpoints.
2. Saturation and accumulator headroom over long drift/dropout sequences.
3. Event-threshold changes caused by quantization.
4. Division/reciprocal and tanh approximation error.
5. Actual MCU flash, RAM, cycles, latency, and energy.

Those experiments were not performed, so fixed-point numerical equivalence and energy efficiency are not claimed.

## Analog-state investigation

No analog state circuit was built or measured. An analog EMA could remove some digital updates but would add component drift, calibration, interfacing, and variability. There is no evidence in P7 that it adds measurable value; it remains optional future work rather than a requirement.
