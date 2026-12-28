# Criteria written before any held-out run

Development seeds: 101 to 106. Nothing below was tuned on other seeds.

| Set | Seeds | Role |
|---|---|---|
| Original split | 60011-60018, mismatch 61011-61014 | Comparison on the benchmark's own split. Results of the other methods there were already known to the author |
| Fresh split | 71011-71018, mismatch 72011-72014 | Confirmation. Never used before |

## Acceptance

| | Criterion | Threshold |
|---|---|---|
| A1 | Healthy false alarms, lifetimes | <= 5% |
| A2 | Slow wear and slow cooling loss learned as healthy | <= 5% each |
| A3 | Missed slow wear over a lifetime | not above closure learning |
| A4 | Sudden wear during a long stay in a new context, missed | below closure learning |
| A5 | Missed time, 20-minute episodes | not above closure learning |
| A6 | Gradual faults in episodes against the frozen monitor | at least 25% less missed time |
| A7 | Cooling loss latency in episodes | <= 357 s |
| A8 | Wrong causes in 600 episodes | <= 2 |
| A9 | Machines whose healthy life breaks a calibrated bound | <= 10% per channel (exchangeability predicts about 1/31) |
| A10 | Healthy false alarms under unmodelled physics | <= 5% |

## Rejection

* R1. EWMA, CUSUM or a fixed threshold on the same observations matches zones on wear at equal or lower false alarms: the zone engine is unnecessary.
* R2. Assimilation of slow wear is not below that of gated context regression: the certificate does not do its job.
* R3. More than a quarter of machines break a bound on the fresh split: hard bounds are not a workable description.
