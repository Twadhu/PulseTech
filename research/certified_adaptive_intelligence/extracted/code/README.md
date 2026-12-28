# Mission 03: Certified Adaptive Intelligence

Research only. Not a production diagnostic, actuator, safety controller, motor simulator or hardware validation. Python 3.10+ standard library only (executed on Python 3.12.16, Linux x86-64). No installation is needed.

## Reproduce in a fresh directory

From the extracted archive root:

```sh
sha256sum -c SHA256SUMS
cd code
python verify_math.py
python verify_width_and_limits.py
python run_pilot.py --split dev --out ../reproduced_development.json
python run_pilot.py --split heldout --out ../reproduced_heldout.json
```

The original outputs in results/ must remain unchanged. Use a fresh path. JSON numeric metrics/seed counts and verification should be deterministic for this version and platform; host perf timings and peak memory can vary. Do not compare complete JSON hashes for an independently repeated timing run. The preregistration file is exactly the one hashed before the first run. Verify its SHA-256 against the lock. The 3 development seeds and 12 held-out seeds are disjoint; no tuning after the held-out results. Do not use held-out performance to select new settings; make a new preregistration and independent seeds for revisions.

The pilot uses a synthetic algebraic toy sensor model, separate from all previous motor-physics experiments. Frozen and static WCRM-inspired are independent proxies, not the original production engines. The original WCRM algebra verification was rerun and matched; the original Closure and Zone archives were inspected, not run due to missing dependencies. No source copies from previous studies are included or changed. Review PROVENANCE.md for inputs. All stored results retain original scope. The supplementary theorem checks were run after the preregistered pilot and do not change its outcomes.

## Pseudocode (BLWR, one coordinate)

```text
initialize feasible[0] = commissioned_prior
initialize feasible[1..K] = empty
valid = true
on new timestamp:
    if invalid: return domain marked INVALID
    if aligned-block boundary:
        feasible[0] = union(feasible[0..K])
        clear remaining levels
    pred[j] = intersect(reach(feasible[j], allowed_drift), domain)
    if measurement missing:
        next[j] = pred[j]
    else:
        next[j] = intersect(pred[j], clean_witness_interval)
        if j > 0: next[j] = union(next[j], pred[j-1])
    if bounded representation requested:
        merge adjacent intervals outward until each level fits cap
        record local gap loss
    feasible = next
    if union(feasible) is empty: latch INVALID
    return union(feasible), validity, contraction flag, local loss
```

MachinePulse constructs the healthy and fault witness intervals. A total-fault marginal is intersected with the Minkowski sum of the individual fault marginals. This is an outer set, not exact joint diagnosis. If all required certificates are valid, FAULT requires lower total bound >= threshold; NORMAL requires upper bound < threshold; otherwise UNKNOWN. No adaptive output actuates hardware.

## Package map

- code/: complete reference implementation, locked config, exact arithmetic and supplementary checks.
- results/: seed-level and aggregate metrics, WCRM replay stdout and preregistration hash.
- docs/: mathematical proofs (full paper), equation catalog, counterexamples, novelty matrix and provenance; scenario results table.
- GITHUB_INTEGRATION_GUIDE.md: future archive-only proposal. No branch, commit or PR was created.

See the paper for all failed acceptance targets. The candidate is not recommended for deployment.
