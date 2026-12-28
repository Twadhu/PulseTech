# Hardware measurement and observability roadmap

Nothing in this file has been built. Accuracies are design targets. Bench concept and gates A0 to A5 come from mission 08 (PulseTech PR 26).

## 1. Sensors for the first prototype

Pairs of causes that a **passive record** separates in at least the median motor (12 simulated motors, 9 pairs, 3.0 nats needed):

| added instrument | newly separated pairs | assumed calibration error (1 s.d.) |
|---|---|---|
| independent voltage measurement | voltage sensor or magnet; common scale error or magnet; voltage sensor or encoder | 0.5 % |
| independent current measurement | current sensor or magnet; common scale error or magnet | 1 % |
| second housing sensor, other type and place | slow sensor or slow housing (10 of 12 motors); raises cooling or housing sensor from 10 to 12 of 12 | 0.4 K |
| air temperature beside the motor | raises cooling or warm air from 10 to 12 of 12 | 0.3 K |
| second speed sensor | voltage sensor or encoder | 0.3 % |
| shaft torque sensor | common scale error or magnet | 3 mNm |

**Order:** voltage, current, second housing sensor, air temperature. The greedy calculation chose voltage first for all 12 motors. The torque sensor is the most expensive one and adds the least.

**"Independent" is a wiring rule.** Own shunt or Hall element, own converter, own reference voltage, own supply. Two channels of the same converter share the scale error of its reference. A second value calculated from the same sensor is not a second measurement.

Without new sensors, speed and load steps separate 8 of the 9 pairs, and a run with the motor uncoupled all 9.

## 2. Bench, phase 1 (supervised, low voltage)

* 6 to 12 V, current limit 1 A in the supply, fuse, hardware stop, a person present
* small brushed DC motor, openable coupling, known weight or generator as load
* microcontroller with hardware time stamps (mission 08 proposes an RP2350 board), current and voltage monitor, encoder, two digital thermometers
* reference instruments: calibrated multimeter, current clamp, optical tachometer, contact thermometer

This motor is smaller than the simulated one. The nominal values, ranges and priors of the module must be set again **before** the first diagnosis.

| step | work | stop or go |
|---|---|---|
| 1 | calibrate every channel against a reference, estimate noise and drift | noise model of the module replaced by measured values |
| 2 | commission 3 or more healthy motors, repeat on 3 days | do four balances explain healthy records? If not, the model is refuted and revised |
| 3 | benign changes: load, room temperature, warm start | false alarm rate with denominator |
| 4 | reversible faults: series resistor, sensor offset in software and hardware, blocked cooling, friction brake | blind labels held by another person |
| 5 | two faults at once, common-cause sensor error | compare with C-01 to C-05 |
| 6 | publish all records, including failures | |

Suggested preregistered questions: share of confident errors, share of abstentions, false alarms per healthy hour, agreement with the simulated rates.

## 3. Runtime path

| stage | content | reason |
|---|---|---|
| Python (now) | research module | correctness first |
| C/C++ on a PC | sensitivities, linear algebra | about 1 s per belief update today; most time goes into fits |
| microcontroller | acquisition, time stamps, limits, residual of the healthy model, signed reference state | small, fixed-size computations |
| FPGA | parallel fits, only if step 4 shows that latency matters | needs a measured bottleneck |
| custom NeuroCore processor | open question | only after measured energy and latency on the stages before |

**Stays conventional:** calibration, heat and voltage balances, covariance algebra, authorisation, hashes, logging.

**Neuromorphic methods may be tested for:** event-based acquisition with long quiet periods, always-on wake-up detection before the full calculation, high-rate vibration or current signals that are not used yet. The test is energy per correct decision at equal error rate, measured on hardware, against a conventional baseline. In our simulations event-driven updating skipped a third of the updates without a useful gain in cost.

## 4. Hardest open problems for a university project

1. **Model error.** Evidence ratios assume that one hypothesis is true. How can a diagnosis stay valid when all are slightly wrong?
2. **Common-cause errors.** Which minimum of independent instruments guarantees detection, for given cost?
3. **Two and more mechanisms.** The number of classes grows quickly; which search has a bounded risk of omission?
4. **Joint changes of the environment.** Room and load together cause most false alarms.
5. **Learning without labels.** When may a reference follow wear, if a slow fault looks the same?
6. **Calibration of uncertainty** on real machines, with guarantees under stated changes of conditions.

## 5. Programme

| phase | duration (estimate) | result |
|---|---|---|
| 1 bench and healthy data | 3 to 4 months | open data set, revised model |
| 2 blind fault study | 4 to 6 months | first physical error rates |
| 3 runtime in C++ and microcontroller | 4 to 6 months | measured latency and energy |
| 4 hardware comparison | 6 to 12 months | decision for or against FPGA and own processor |

Needed from a university: laboratory space with electrical safety supervision, calibrated instruments, a person who holds the blind labels, advice on system identification.
