# Equation catalog

| ID | Law | Origin / assumptions | Interpretation and status |
|---|---|---|---|
| E1 | H^- = (H + D) intersect Theta | Minkowski sum; Markov allowed increments; independent Cartesian pair for minimality | Established reachability, applied to healthy memory |
| E2 | support(H + D) = support(H)+support(D) | Standard convex/set support calculus; sup finite | Exact directional expansion |
| E3 | X_t^j = (R(X_(t-1)^j) intersect I_t) union R(X_(t-1)^(j-1)) | Set-valued dynamic programming; scalar lattice, aligned block K, known bounds, missingness | Exact per scalar until capped; proposed project-level architecture, novelty unverified |
| E4 | Q = {x: count of drift-transported witnesses containing x >= n-K} | q-relaxed intersection; common valid bounds | Outer estimate, not trajectory-exact |
| E5 | diam Q <= (2K+1)-th smallest interval width | n > 2K, nonempty Q; pigeonhole proof | Conditional quantitative recency/width design; priority unverified |
| E6 | h_next = h + alpha clip(w-h) | Huber robust point update, known context | Shadow point only, not certificate |
| E7 | limsup absolute error <= epsilon + rho/alpha | All clean unclipped updates, 0 < alpha <= 1 | Conditional scalar contraction; no global guarantee |
| E8 | radius = r_h dot abs(a-A^T lambda) + r_z dot abs(B^T lambda) + sum_j r_j dot abs(sum_(i<j) A_i^T lambda_i) + epsilon dot abs(lambda) | Shared bounded increment boxes; WCRM linear model extended | Sharp Cartesian radius; prefix cancellation demonstrated against direct age bound; novelty not established |
| E9 | Clean output tube separation; >2K disjoint frames in some block prohibits a common corrupted record | Two fixed admissible histories, nonempty independent framewise clean sets, arbitrary per-block corruption | Exact restricted indistinguishability; not a full nonlinear observability theorem |
| E10 | (abs(q-s)+abs(q))/abs(s) >= 1 | Same histories, two feasible healthy/fault worlds, s != 0 | Impossibility of universal adaptation and zero assimilation; triangle inequality |
| E11 | local gap error floor((b-a)/2) | Inclusive integer intervals with endpoints a,b | Outward compression local loss, not a lifetime error bound |
| E12 | at least ceil(log2(binomial(M,n))) bits | Exact representation of n singleton-consistent states with K=n-1 from M | Counting lower bound; approximate methods may do better |
| E13 | H_new contains T(H_old) + U | Validated cross-context transformation and error set | No unvalidated transfer |
| E14 | FAULT iff lower>=threshold; NORMAL iff upper<threshold, else UNKNOWN | All required sets valid and contain true state | Conditional sound verdict; not availability or safety certification |
