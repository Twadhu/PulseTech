# P11 physical-model corrections

## Scope

Base: `4ebdfa30569190d9158ffaff676ef02e1c322a65`.

Branch: `research/p11-physical-model-corrections`.

This branch is deliberately separate from `research/independent-anchored-diagnosis`. It corrects the low-voltage DC motor twin and its estimator; it does not change anchored-diagnosis thresholds or claim validation on a physical motor.

## Independently reproduced defects

The supplied `experiments/independent/p11_checks.py` was run against the untouched P11 base.

### Inductive-voltage omission

The estimator fitted `V = R i + Ke ω` to transient data even though the twin uses

```text
V = R(T) i + L di/dt + Ke ω.
```

| True R (Ω) | Original estimate (Ω) | Independent check with `L di/dt` (Ω) |
|---:|---:|---:|
| 1.5 | 1.58196707797 | 1.50016756758 |
| 2.0 | 2.08183186820 | 2.00029357239 |
| 2.5 | 2.58156792802 | 2.50045526144 |

The approximately `0.082 Ω` high bias is confirmed.

### Incorrect thermal scaling

Original `thermal_scale` multiplied the entire `(heating - cooling)` term. It therefore scaled the approach rate but cancelled out of steady-state temperature. Reproduced steady temperatures for scales `1.0`, `0.5`, and `2.0` were `48.0400004291`, `48.0394949006`, and `48.0400000464 °C`.

### Cooling changed mechanical load

`virtual_intervention` passed `load_torque_nm * cooling_scale` to the intervention twin. With `cooling_scale=0.5`, reproduced speed changed from `11.3433073303` to `14.2008815471 rad/s`. A cooling parameter must not directly rescale external mechanical load.

Temperature-independent resistance and omitted viscous-friction heat were also confirmed directly from the base equations.

## Corrections

### Electrical identification

`estimate_dc_electrical_parameters` now accepts keyword-only `inductance_h` and `sample_period_s`. For transient data it subtracts the known `L di/dt` before fitting resistance and back-EMF constant. Both values must be supplied together and be finite and positive. Omitting both retains the algebraic fit for steady-state data and backward compatibility.

The P11 challenge benchmark now supplies the actual inductance and sample period. Residual variance uses the two-parameter residual degrees of freedom.

### Temperature-dependent resistance

The twin uses

```text
R(T) = R25 * resistance_scale * [1 + α (T - 25 °C)].
```

The default coefficient is `0.00393 /°C`; it is configurable and validated. Nonpositive resulting resistance and invalid parameters are rejected. `steady_state` accepts an optional temperature and defaults to ambient for compatibility.

### Cooling and heat flow

`thermal_scale` now multiplies cooling **conductance**, not heating and cooling together:

```text
Q_cooling = (T - T_ambient) * thermal_scale / R_th
C_th dT/dt = I² R(T) + η_friction b ω² - Q_cooling.
```

`friction_heat_efficiency` is explicit, defaults to `1.0`, and is constrained to `[0,1]`. The term `bω²` has units `(N m s/rad)(rad/s)² = N m/s = W`; radians are dimensionless. External load torque is unchanged by `cooling_scale`.

## Corrected numerical checks

The updated P11 challenge reports:

| True R (Ω) | Corrected estimate (Ω) | Absolute error (Ω) |
|---:|---:|---:|
| 1.5 | 1.49971055616 | 0.00028944384 |
| 2.0 | 1.99965675265 | 0.00034324735 |
| 2.5 | 2.49967482647 | 0.00032517353 |

Rerunning the independent thermal/cooling script after correction gives:

| Quantity | Result |
|---|---:|
| Steady temperature, `thermal_scale=1.0` | 51.5789506843 °C |
| Steady temperature, `thermal_scale=0.5` | 74.8015754723 °C |
| Steady temperature, `thermal_scale=2.0` | 38.8011562989 °C |
| Reference speed | 11.3313442112 rad/s |
| Speed with `cooling_scale=0.5` | 11.3313388417 rad/s |

The remaining speed difference of about `5.37e-6 rad/s` is indirect electro-thermal coupling through `R(T)`, not direct load scaling. Temperature values differ from the original `48.04 °C` because friction heat and temperature-dependent resistance are now included.

The legacy algebraic estimator in that independent script still reports biased resistance because the script does not pass inductance/sample period. The corrected benchmark and regression tests exercise the new transient API; the independent script itself was not modified.

## Regression evidence

Focused P10/P11 result: **18 passed**. Ruff passed for all changed Python files, and `git diff --check` passed.

Added analytical tests verify:

- transient resistance recovery for three true resistances;
- exact `R(T)` contribution to electrical dynamics;
- cooling-conductance steady temperatures;
- no direct current/speed derivative change from cooling at fixed state;
- friction heat equals friction power times thermal efficiency.

Existing steady-state closed-form verification now evaluates resistance at the simulated operating temperature.

## Remaining limitations

- The lumped thermal model assumes a single body temperature and Newtonian cooling.
- The default copper temperature coefficient and fraction of friction heat entering the motor body require identification for a real motor.
- `np.gradient` estimates `di/dt` from sampled current; acquisition filtering, nonuniform sampling, and derivative-noise sensitivity remain physical-integration tasks.
- No efficiency map, magnetic saturation, inverter dead time, bearing model, or multi-node thermal model is claimed.
- All verification is software/simulation evidence. Bench calibration and independent measurements remain necessary.
