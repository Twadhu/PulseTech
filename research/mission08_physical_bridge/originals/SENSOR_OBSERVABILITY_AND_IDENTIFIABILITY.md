# Mission 08 | Sensor observability and identifiability
**Version 1.0 | 27 December 2026 | Independent research, no physical test**

## 1. Scope and model

Prototype: isolated low-energy permanent-magnet brushed DC motor, fixed direction in first physical experiment, measured terminal DC voltage. The public DC dataset uses signed PWM counts and **is not** terminal voltage. The hydraulic dataset is a distinct physical rig. A BLDC/inverter/AC induction motor needs different equations, higher bandwidth, isolation, and a new validation study.

Let x = (i, omega, T_h) be winding current, shaft angular velocity and housing temperature, in A, rad/s and deg C. Inputs are terminal voltage V and measured ambient T_a; unknown mechanical load torque tau_L, extra drag tau_f, and unmeasured heat q_x enter the dynamics:

```text
L di/dt = V - R_w(T_w) i - k_e omega
J domega/dt = k_t i - b omega - tau_L - tau_f
C_h dT_h/dt = eta R_w i^2 + b_h omega^2 - h(T_h-T_a) + q_x
```

The real winding temperature T_w is latent and normally differs from housing T_h. A multi-node thermal circuit or independent winding-resistance test is required to infer it. The illustrative numerical plant in hil.py fixes R and represents housing heating with eta=0.8 and b_h=b; it is not a fitted real motor. Copper-like R_w(T_w)=R_ref[1+alpha(T_w-T_ref)] requires an identified alpha/temperature relationship, not an assumed housing temperature correction. Unknown supply droop is not inferred from PWM.

Measured channels y_j(t_j)=g_j z_j(t_j)+b_j+d_j(t_j)+epsilon_j, where gain g, offset b, drift d and random measurement errors can be correlated. Timestamp t_j is capture/window midpoint and not arrival; t_j <= t_frame. Missing, clipped, invalid calibration or stale channels are **not samples of zero**. Store corrected number only when valid; invalid numeric placeholder zero is never interpreted as physical zero. Covariance Sigma and interval bounds are different objects. For residual r=s^T y + c, variance = s^T Sigma s; off-diagonal terms must be retained (e.g. V and I share INA226 reference/shunt, temperature sensors share chamber reference). A conservative absolute bound is sum_j |s_j| e_j + model remainder + sum_j |s_j| D_j |t_j-t_ref|, where D_j is an independently justified slew bound. If no bound or compatible calibration exists, abstain. Do not learn error bounds during unresolved deviation. Time drift and sample-to-sample correlated systematic error do not shrink by 1/sqrt(N).

## 2. Observability is not diagnosis

For the fixed, linearized plant at i=0.6 A, omega=130 rad/s, T_h=30 C, known inputs and fixed parameters R=4 ohm, L=0.01 H, k_e=k_t=0.025 in SI, J=0.0006 kg m^2, b=0.0004 N m s/rad, C_h=18 J/K, h=0.25 W/K, local A is

```text
[-R/L       -k_e/L     0      ]
[ k_t/J     -b/J       0      ]
[1.6 R i/C  2 b w/C   -h/C   ]
```

For y=Cx, stack O=[C; CA; CA^2]. Exact local structural logic: I and speed depend on first two states only, so their observability rank cannot exceed 2. Direct I+speed+housing observes all three (C=identity). Housing alone can have rank 3 at this specific nonzero point under known inputs/parameters because thermal dynamics couple states; it does **not** prove practical observability, unknown-input observability or identify faults; its small singular value and mixed units make it ill-conditioned and physically slow. Measured numerical singular values in mission08_results.json are unscaled and illustrative only; do not compare magnitudes without scaling units. Local rank does not establish global nonlinear identifiability, nor identify hidden winding temperature.

| Instrumentation | What is constrained | What remains confounded |
|---|---|---|
| speed only + drive command | dynamic speed response under known input model | voltage droop vs torque/load vs motor constants vs encoder; no current |
| V + I | electrical power, winding-like residual if speed known/zero in a permitted test | back EMF vs R change in motion; load versus friction; no thermal cause |
| V + I + speed (minimum useful electrical subset) | integrated electrical residual; R, k_e with persistent independent excitation and valid calibration | load vs drag; voltage/current/encoder bias; winding vs housing; hidden heat |
| add T_h | housing trend and temperature limits | ambient variation vs cooling, winding temperature, heat-source ambiguity |
| add T_a (recommended five measured channels) | measured temperature rise and environmental covariate; conditional heat-balance residual | cooling loss vs unmeasured heat, motor drag vs external load, several sensor biases |
| add vibration | extra evidence of motion-related phenomena if mounted/calibrated/bandwidth adequate | not unique bearing/fault labels; low-rate vibration misses high-frequency signatures |
| independently calibrated current/speed reference; known load or torque fixture | separates specific pairs under bounded uncertainty | not all combined or correlated faults; same-reference common-mode faults remain possible |

## 3. Constructive impossibility examples

### A. Load torque versus external mechanical drag
For any nonnegative function d(t), compare two machines with identical x(0), V, T_a and other parameters:
- A has tau_L'=tau_L+d, tau_f=0.
- B has tau_L'=tau_L, tau_f=d.
Assume the extra drag dissipates heat outside the observed motor housing (e.g. coupling versus external load). The right-hand sides of all three ODEs are identical at all x,t. Under local Lipschitz continuity, uniqueness gives x_A(t)=x_B(t), so all five measured traces agree exactly even with ideal sensors. No deterministic classifier can always distinguish these two causes; equal-prior error is at least 1/2 on this indistinguishable pair if forced to label. No vibration law is specified; optional vibration does not magically break the equality. Independent torque/location evidence or intervention under external safety authorization is necessary. Executed 100 simulation steps: maximum state difference 0.

For internal viscous drag change delta_b, choose unknown load tau_L'=tau_L+delta_b*omega and unknown heat compensation q_x'=q_x+delta_b*omega^2 (assign signs relative to compared world). Without constraints on load/heat these can also match. Do not assume such nuisance changes are typical; existence refutes universal identification.

### B. Resistance change vs voltage sensor bias plus heat nuisance
At constant electrical and mechanical equilibrium i*=0.6 A, omega*=130 rad/s, tau_L=k_t*i*-b*omega*, compare true R_A=4.8 ohm, applied V_A=R_A*i*+k_e*omega*; world B has R_B=4 ohm, actual V_B=V_A-0.48 V and voltage sensor offset +0.48 V. Allow heat input q_x,B=q_x,A+eta*(R_A-R_B)*i*^2 so thermal trajectories agree. At equal initial housing T, measured V, I, omega, T_h, T_a coincide. The executed simulation found max state difference 1.11e-16 (floating roundoff). This refutes unconditional root-cause attribution even for five channels. No need to assume these are equally likely in real systems; likelihood needs independent evidence. Changing operating conditions with calibrated references can disambiguate some cases.

### C. Cooling vs ambient vs unknown heat
At steady state h(T_h-T_a)=P_loss+q_x. With T_h alone, any h'>0 admits T_a'=T_h-(P_loss+q_x)/h'. With measured T_a, h and q_x remain exchangeable via q_x'=q_x+(h'-h)(T_h-T_a). A measured temperature trajectory constrains combinations, not unique h absent an independent heat model. Sensor temperature offset may imitate altered rise. Do not diagnose cooling simply from a warm housing.

### D. Bias, scale and insufficient excitation
At steady electrical points V=R I+k_e omega. If all observations satisfy I=c omega, the two regressor columns are proportional and any (R+delta,k_e-c delta) gives identical voltage. Rank=1. With diverse measured voltage/load, rank can reach 2, but a full rank **biased** regressor need not identify true parameters. A constant unknown offset in I can be mistaken for R or back EMF change; admitting offset as another parameter may still be unidentifiable. Encoder/front end calibration and supply voltage checks required. 
For vibration, the proposed low-cost sensor does not resolve every shaft/bearing frequency and its mounting transfer function is unknown. Use as advisory feature only.

## 4. Commissioning equations and acceptance

Integrate the electrical equation over window [a,b]:

```text
Y = integral V dt - L (i_b-i_a)
Phi = [integral i dt, integral omega dt]
Y = Phi theta + e ; theta=[R, k_e]^T
theta_hat = argmin ||W^(1/2)(Y-Phi theta)||^2
```

Use non-overlapping windows with valid aligned timestamps, known L or separately fit it under excitation; if estimating L, add endpoint current change as third regressor and check rank after unit scaling. Prefer QR/SVD, never invert an ill-conditioned normal matrix. Whiten only if the covariance is justified; errors-in-variables and systematic drift bias LS, so bounds and independent calibration are mandatory. For mechanical J, b, k_t, measure or constrain load using a rated fixture; without torque reference, do not fit arbitrary load and b as if identifiable. Thermal C/h require identified loss and long, safe cycles, independent ambient and housing transfer measurements.

Synthetic held-out experiment (6 one-second training phases, 4 separate test phases, 24/16 nonoverlapping 200 ms windows, known L; actual 10 ms logged cadence in fixture):
- bounded perturbation: R=4.02343 ohm, k_e=0.0244644 V s/rad, errors +0.59%, -2.14%; held-out residual RMS 0.01822 V, pass 5%/0.10 V criterion.
- current offset +0.15 A: R=3.60102, k_e=0.0239147, errors -9.97%, -4.34%; residual RMS 0.16228 V, fail. Full scaled rank remains 2.
- noiseless still has discretization error; full results preserved. Model is synthetic, code and seeds provided.

Commissioning gate: qualified technician verifies calibration, machine identity, serial numbers, guards and independent supply protection; archive raw traces, calibrated data, uncertainty model and parameter confidence/intervals; reject poor rank, large holdout residual or out-of-envelope conditions. Freeze versioned commissioning evidence and reference. New operating contexts are proposed by evidence only and require separately authorized review.

## 5. Diagnostic adapter

Electrical fixture uses residual r=V-RI-k_e*omega-L*(I-I_prev)/dt and conservative interval e_V+R e_I+k_e e_omega+ L(e_I+e_Iprev)/dt + 0.12 V illustrative remainder. Three consecutive violations trigger a demonstration deviation latch only; this is **not** Mission 06 temporal intelligence or a physical acceptance rule. Slow tach window and sequential V/I sample times need synchronization and slew allowance; the real implementation must use aligned windows or additional dynamic uncertainty and reject rapid transients. The HIL fixture uses synchronous nominal 100 ms frames, not hardware timing. Keep the known-healthy reference immutable and distinguish within-electrical-reference from globally healthy. An independent instrument disagreement is contradictory, not automatic identification of which sensor failed. Missing evidence blocks a new positive verdict but never clears stored evidence. External maintenance proof + independent authorization + fresh verified evidence must release the latch. 
