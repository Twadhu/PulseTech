# Equation catalog

Symbols: x extended state (18 parameters, 18 law coefficients), S_u sensitivity and C_u noise covariance of experiment u, P0 healthy scatter,
h hypothesis with prior mean f_h and variance D_h on a few coordinates, class k = (known causes, component with an unknown law), α = 0.05.

| # | Equation | Status |
|---|---|---|
| E1 | Component law with an open slot: y_c = φ_c(x_c; θ_c) + y*_c Σ_j a_j (x_c / x*_c)^j, j = 0, 1, 2. All a_j are dimensionless. | model |
| E2 | z_u = h_u(x) + e, e ~ N(0, C_u + V_v), v one of 7 noise variants (nominal, five erratic channels, anything). | model |
| E3 | H = Σ S'C⁻¹S, g = Σ S'C⁻¹(z − h + Sx). H̃ = H − H(I + P0H)⁻¹P0H, g̃ = g − H(I + P0H)⁻¹P0 g. | known algebra |
| E4 | −2 log p(z given h) = c̃ + log det(I + D J) − 2f'g̃ + f'Jf − b'(D⁻¹ + J)⁻¹b, with J = H̃ on the coordinates of h and b = g̃ − Jf. One matrix gives the evidence of all 663 hypotheses. | exact for linear models, checked to 2e-13 |
| E5 | E_k(t) = [Σ_{h not in k} π_h p_h(z)] / (1 − π(k)) ÷ [Σ_{h in k} π_h p_h(z)] / π(k). | known construction (Bayes factor) |
| E6 | P_k(sup_t E_k(t) ≥ 1/α) ≤ α for every planner that uses past data only. | Ville's inequality |
| E7 | Claim rule: state L only if E_k ≥ 1/α for every class k that contradicts L. Then P_k(state a claim that k contradicts) ≤ α, with no correction for the number of classes. | intersection–union, applied to components |
| E8 | For one fixed law g: threshold grows by ½‖g‖² + ½ log det(I + C⁻¹BKB'). | known regret identity, checked |
| E9 | Planner: maximise Σ_L π_L Σ_k min(KL_u(L‖k), 1.5 m_k) / m_k / cost_u, m_k = missing log evidence against k. | adapted |
| E10 | Separation of component a from b: D(a given b) = H̃_aa − H̃_ab(H̃_bb + Λ_b)⁻¹H̃_ba. | known form (Schur complement), new use |
| E11 | Blind spot: if p_h(z_u) is the same for all listed h, then I(h; z_u given past) = 0 for every prior and history. | elementary |
| E12 | Coverage cap: if a twin b must be named wrongly with probability at most ε, then P_a(name a) ≤ Φ(z_ε + √S), S = d'N⁻¹d over the whole permitted menu. | Neyman–Pearson |
| E13 | E_a[cost] ≥ kl(1 − ε, ε) / max_u (KL_u(a‖b) / cost_u). | transportation bound, known |
| E14 | Sandwich: N_min ≤ N ≤ N_max. Impossibility uses N_min in E12, achievability uses N_max. | corrects the previous study |
| E15 | Speed: w ≤ max{w_enc(1 + 0.015), w_emf(1 + 0.05)} if at most one of the two routes is faulty. | simple, new in this project |
| E16 | Winding temperature: the two-node heat model is cooperative, so the harsh corner bounds every admissible trajectory. | comparison theorem |
