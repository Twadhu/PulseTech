# Studio 2.0 research integration guide

Interface version `umil.research/1.0`. The application stays as it is; this module is called from outside and returns one JSON object.

## 1. Call

```python
from umil.adapter import run
response = run(request)          # own process, default limit 180 s, at most 900 s
```

From another language, write the request to a file and call `python -m umil run request.json -o response.json`.

`run` returns an answer for every failure we tested: bad input, missing package, crash of the worker, time limit. `handle(request)` is the same without a separate process and without a time limit.

## 2. Request

| field | meaning |
|---|---|
| `schema_version` | `umil.research/1.0` |
| `request_id` | free text up to 128 characters, returned unchanged |
| `operation` | `capabilities`, `diagnose`, `reconstruct`, `identifiability`, `archival_replay` |
| `machine` | `machine_id`, `context_id`, `epoch_id`, `machine_class` (only `pmdc-5ch`) |
| `commissioning` | the healthy reference: 13 base values, mean and covariance, bound to machine and epoch |
| `records` | measurements in the order in which they were made |
| `options` | `comparators`, `propose`, `place` (for `reconstruct`), `time_limit_s`, `archive_id` |

**Records.** Each has `record_id`, `experiment` (a name from `capabilities`), `start_time_s`, `source` (`simulation`, `bench`, ...), four channels, air temperature, housing temperature at the start, and a tool reading when the experiment uses an instrument. The first record must be the `passive record`.

**Units.** Every value carries its unit. Accepted: A, mA; V, mV; rad/s, rpm; degC, K, mdegC. The module converts.

**Time.** `start_time_s` is in seconds on one monotonic clock per request. Values are means over the bins listed in `capabilities`. Records must not overlap.

**Missing values.** Write `null`. A missing reading is left out of the evidence, never replaced. At most 20 % per channel and record; otherwise `insufficient_data`. NaN and infinity are refused.

## 3. Response

| field | meaning |
|---|---|
| `status`, `status_meaning`, `reason` | see section 4 |
| `statement` | present only for definite states: places, listed causes, relation (`all of these places`, `one of these places`, `at least this place`) |
| `candidate_causes` | ranked, with `posterior_share`, `log_evidence_against`, `not_rejected` |
| `unresolved_alternatives` | candidates that the data have not rejected and that differ from the statement |
| `unverified_components` | places about which the data say too little. Always show them |
| `contradictions` | between methods, or between records and every structured hypothesis |
| `methods` | every method with its own status, statement and version hash |
| `agreement` | relation of each comparator to the primary method |
| `uncertainty` | kind, rejection level and scope |
| `evidence_refs` | SHA-256 of every record used |
| `proposal` | next useful experiment; `requires_human_approval` is always true |
| `authority` | actuator commands, safety certification and memory write: always `NONE` |
| `provenance` | live or replay, module version, hashes of request, reference and noise model |
| `result_sha256` | hash of the answer without the run time; the same input gives the same hash on the same library versions |
| `runtime` | seconds, Python and library versions |

## 4. Status and display

| status | suggested wording |
|---|---|
| `supported_statement` | "Supported by the model: ..." plus unverified places |
| `partial_identification` | "At least ... deviates. A second cause is open." |
| `candidate_set` | list, no ranking by colour |
| `contested` | show both statements side by side |
| `no_material_deviation` | "Nothing of the declared size found." Not "healthy" |
| `unresolved` | "Not decided", with the proposed experiment |
| `no_hypothesis_fits`, `model_mismatch` | "The model does not explain these records." |
| `insufficient_data`, `out_of_distribution`, `incompatible_assumptions`, `invalid_input` | show `reason` |
| `numerical_failure`, `dependency_unavailable`, `time_limit` | technical failure; no diagnosis was made |
| `reported` | table or listing, no diagnosis |
| `archival_replay` | permanent label "archival replay" |

## 5. Several methods

Fix 1 is the primary method. Mission 04 reads the same records as comparator. There is no vote and no merged probability, because the methods have different hypothesis lists.

`agreement.relations` says for each comparator: `same places`, `compatible`, `conflict`, `comparator finds a misfit`, `comparator abstains`, `only comparator states`, `neither states` or `comparator failed`. A conflict changes the overall status to `contested`.

**Show agreement as information, not as a quality mark.** We tested in a preregistered pilot whether statements supported by mission 04 are safer. They were wrong in 10 of 44 cases, the others in 43 of 153; the difference is not distinguishable from zero. For this reason the interface has no "confirmed by two methods" flag.

## 6. Limits

Request at most 2 MB. Time limit 0 to 900 s. Memory about 250 MB per worker; run at most as many workers as there are free cores. The first call after installation compiles for one to three minutes: call `python -m umil warmup` during installation.

## 7. Compatibility rule

Fields may be added within version 1.x. Removing a field or changing a meaning needs version 2. Unknown request fields are refused.
