# Counterexample collection

1. **Healthy/fault equivalence:** y=h+f. Worlds (h,f)=(s,0) and (0,s) yield identical observations. Sum of normalized adaptation and assimilation errors >=1. No estimator can guarantee both small without extra information.
2. **Latest frame ambiguity:** if abrupt change is allowed and K>=1, one recent contradictory observation can be a true fault or corruption. A healthy certificate may remain unavailable even with a perfect earlier healthy history. The pilot's healthy UNKNOWN rate is 95.71%.
3. **Relaxation cannot prove trajectory existence:** h(0)=0, h(1)=3, drift <=1; transporting both to t=2 gives overlap at 2, despite infeasible consecutive clean states. Sequential outer constraints may eliminate this instance; the relaxed block alone is insufficient.
4. **Frozen reference:** a legitimate change eventually leaves a stationary set; a small residual cannot restore the guarantee. Static WCRM-inspired proxy fails its assumptions in the pilot, not a reproduction of WCRM.
5. **Unclipped point error bound is conditional:** persistent drift bigger than alpha*clip radius makes a clipped estimate lag increasingly until bounded by a domain.
6. **Nonempty does not prove validity:** incorrect sensor coupling can leave a plausible model state that excludes reality; nominal BLWR incurred 71 healthy and 9 fault violations while flagged valid in model mismatch.
7. **Local approximation error cannot control future intersection:** A={0,100}, B={1,100}, J={0,100}; directed distance from A to B is 1; after intersection it is 100. This particular example is not an outer compression. For an outer approximation take A={0,100}, B={0,1,100}, J={1,100}; directed distance from B to A is 1, but from B intersect J to A intersect J is 99.
8. **Finite exact memory:** arbitrary n-point sets from M states under n-1 outliers force distinguishable memberships, so fixed small memory cannot represent all exact sets.
9. **First-order geometry fails:** G(h,f)=(h+f,f^2) has coincident healthy and fault directions at zero; second derivative can separate if squared fault exceeds doubled noise. G(h,f)=h+f is indistinguishable globally.
10. **Broad envelope not free:** mismatch robustness improved under the known enlarged envelope but nominal healthy UNKNOWN reached 100%, and gradual miss 19.68%.

Theorems and their assumptions are in MATHEMATICAL_PROOFS.md. Executable mathematical fixtures are in verify_math.py and verify_width_and_limits.py. The synthetic observations are not physical validation.
