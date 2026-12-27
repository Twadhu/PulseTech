# NeuroCore First Hardware Prototype | Engineering specification
**Mission 08 | 27 December 2026 | Design only, host reference tested**

## 1. Scope and gate
Build a guarded, isolated **6-12 V DC brushed motor** test bench, no mains motor, no high-energy flywheel, no aircraft/vehicle/medical equipment, no autonomous control. Select low-inertia motor whose datasheet, rated running current, stall/inrush, torque, shaft speed and thermal limits fit an approved current-limited bench supply, shunt and protection. Target <=1 A rated run, measurement range +/-2 A is an encoding capability, NOT permission to operate at 2 A. Verify actual motor, drive sensor, supply and relay before any connection. A qualified lab supervisor must review electrical and mechanical design. The software output is read-only advisory; it cannot power or stop the motor.

## 2. Platform choice
| Platform | Relevant published capability | Decision |
|---|---|---|
| Raspberry Pi Pico 2 (RP2350) | 150 MHz M33 or Hazard3 dual core, 520 KB SRAM, 4 MB board flash, USB, PIO, I2C/SPI | Preferred first bench; external accurate digitizers, PIO for encoder, USB CDC wired transport, large static memory margin. Use one core first. No measured target time. |
| Raspberry Pi Pico (RP2040) | 264 KB SRAM, PIO, USB | If already owned, ample for bridge; no need to buy Pico 2. |
| STM32G431 | Cortex-M4F up to 170 MHz, 32 KB SRAM, fast ADCs/timers, motor control peripherals | Preferred next for simultaneous ADC/current waveform, triggered DMA and tightly controlled motor drive research. Less RAM, stronger analog path. Separate protected controller, not this observer. |
| ESP32-S3 | 512 KB SRAM, USB, DMA, motor PWM and Wi-Fi | Useful later connected edge UI; radio/task timing and privacy add complexity, no advantage for initial wired observer. External precision ADC advised. |

Source: official vendor datasheets in report references. Exact board variants/pinout and electrical levels must be verified. No comparison measured on target hardware.

## 3. Sensor topology and block-level connection drawing

```text
   Current-limited isolated DC bench supply
      + --> appropriately rated fuse --> DC-rated safety cutout contact --> rated shunt --> MOTOR +
      - ------------------------------------------------------------------------------> MOTOR -
              Independent protective enclosure, fixed mount and guarded shaft
              NC emergency stop --> independent supervised cutout/manual reset loop
              Independently reviewed transient suppression and isolation/disconnect

   INA226 differential shunt taps (Kelvin; bus sense at motor terminal)
      --> I2C 3.3 V, ALERT/read-ready (data only) --> RP2350
   Encoder (verified quadrature/voltage/edge count; level translator if needed)
      --> PIO/timer capture --> RP2350
   Housing bonded DS18B20 and separate shielded ambient DS18B20
      --> 1-wire, distinct ROM IDs, CRC, external 3.3 V power --> RP2350
   Optional ADXL345 rigid housing mount --> SPI 3.3 V --> RP2350
   RP2350 --> owned local USB CDC / suitable isolator --> MachinePulse Studio (read-only)
   External independent meters/tach/load reference --> technician evidence journal
```

This is a functional diagram, not wiring permission, a PCB layout or a certified emergency stop circuit. The supervisor selects an appropriately rated DC interrupting circuit with manual reset, suppression, protective earth/isolation where required, disconnect and guard; do not assume any generic relay board or MCU GPIO meets safety requirements. Use terminal blocks/enclosure and strain relief, no breadboard in motor-current path. Consider motor inrush and back-EMF; suppression must not defeat stop behavior or damage rated components, and must be checked by qualified staff. No automatic restart after loss of power/E-stop. Stop may leave stored mechanical energy; wait until complete rest and isolate before access. If bench connection or isolation unresolved, keep motor unpowered.

### Pin assignment proposal, not a validated electrical schematic
Pico 2 GP4/GP5 I2C0 SDA/SCL (check actual board pin mapping), GP6/GP7 encoder A/B, GP8 1-wire, GP10/GP11/GP12/GP13 optional SPI1 SCK/TX/RX/CS (verify alternate functions and SDK), GP9 optional alert, GND and regulated 3.3 V only after compatibility review. No motor drive pin. INA226 high-side board must handle actual common-mode voltage and shunt power, polarity, Kelvin routing and bus sense location; I2C pull-ups to 3.3 V (check module, not all modules safe). Ensure verified voltage-level translation for encoder outputs; do not apply 5 V to MCU pins. Galvanic isolation or deliberately reviewed common-reference architecture required between motor supply, sensor electronics and host PC; avoid ground loops, never defeat earth safety. No connection to mains.

## 4. Acquisition timing and calibration
| Channel | Proposed actual sampling and representation | Gate |
|---|---|---|
| V terminal voltage, I shunt current | INA226 sequential shunt and bus conversions, e.g. 588 us each, averaging 4 -> approx 4.7 ms conversion cycle; 100 Hz frame after conversion ready; mV/mA signed (V unidirectional). Shunt board selected for range, accuracy and inrush; verify shunt temperature. | Capture midpoint/sequential skew <=2 ms for configured fast mode; 4-average interleaving/device register semantics require measured skew; if not justified choose one average and appropriate anti-noise filtering or migrate. |
| speed | encoder hardware count or edge timestamp; 100 ms rolling window reported at 10 Hz, midpoint timestamp; signed rpm computed 60*delta_count/(counts_per_rev*delta_t_s). Specify whether counts per motor or gearbox output revolution, quadrature factor and gear ratio; jitter and missed edges checked. | age <=120 ms, physical range +/-12000 rpm encoding; quantization bound 60/(counts_per_rev*window), not shaft safety limit. Low speed resolution improves with interval mode, not invented samples. |
| housing and ambient | two DS18B20 on distinct ROM IDs at <=2 Hz, 10-bit conversion max 187.5 ms, external powered, CRC checked; mC. Mount housing contact with appropriate verified adhesive, ambient sensor ventilated away from direct heating/currents. | age <=1 s; sensor lag measured separately; ambient is NOT winding temperature. |
| optional vibration | ADXL345 SPI configured ODR 800 Hz, 400 Hz nominal bandwidth; validate anti-alias, rigid mounting and range, actual frequencies; validate high-frequency bearing requirements separately. | calibrated 3-axis RMS over 100 ms, mg output and valid timestamp; no claim vibration spectrogram or unique fault. For this reference, absent channel explicitly invalid. |

Raw ADC/counter driver transforms into mV/mA/rpm/mC/mg before the C affine correction. Error array in wire contract is a verified absolute bound in native units, not standard deviation; native commissioning must bound gain, offset, drift, quantization, reference/sensor covariance and timestamp alignment. C code applies bounded gain in ppm and bias with truncation toward zero, checks range, flags missing/stale/saturated/skew. It does not measure actual uncertainty. Example fixture e=(20 mV,10 mA,50 rpm,500 mC,500 mC,50 mg) is **synthetic**, not acceptance limits for instruments. Record calibration ID and immutable signed/controlled profile in host. Uncertainty includes temperature, supply and mounting effects; repeated common-reference errors stay correlated. Compare DMM, independent tachometer and traceable temperature reference at multiple approved points with motor deenergized where appropriate; repeat before/after measurements; log residuals and uncertainty. V/I calibration slope and offset independently, encoder count per rev and direction using guard-safe reference, housing/ambient offset and thermal response in approved temperature range. Verify no clipping or timestamp rollover. See physical protocol.

## 5. Firmware and transport
One core, interrupt/DMA or PIO captures hardware timestamps; nonblocking sensor drivers, static per-channel slots, atomic snapshot on 100 Hz monotonic tick. Use 64-bit us clock and uint32 sequence; session restart on wrap/reboot. 100 Hz frames, slow aligned estimator windows 10 Hz after rate-matching; no extrapolation without uncertainty. 108-byte little-endian NC08 v1 packet, CRC-32; explicit source (SIM=1, REAL_REPLAY=2, LIVE_UNVALIDATED=3). Bytes:
- 0..3 magic NC08, 4 version, 5 source, 6 type=1, 7 zero.
- 8..11 seq, 12..19 frame timestamp us, 20..23 calibration ID.
- 24..28 valid/missing/saturated/stale/bad, 29..31 zero.
- 32..55 signed int32 values, 56..79 uint32 ages us, 80..103 uint32 absolute uncertainty bounds, 104..107 CRC32 over 0..103. Channel order V/I/speed/Th/Ta/vibration.
- exactly one mask per channel, invalid value canonical zero not observation, invalid age may be max uint32. CRC detects accidental corruption, **no authentication**. Host must bind USB port/serial, asset and context/session out of band, validate model/calibration hash, and reject source/epoch changes. Receiver flags sequence gaps and rejects nonmonotonic time or seq. Reconnect requires separate session and controlled continuity review, no automatic anchor reset. No command messages. Framing on USB byte stream: scan magic with bounded resynchronization, verify length/version/CRC, discard and log rejections, handle timeouts explicitly. Host byte-stream framer tested across arbitrary chunks and corruption (298 exact, one gap in damaged stream, 108-byte buffer); actual USB device driver and sensor drivers not implemented.
- A physical acquisition driver must emit invalidity on I2C CRC/bus fault, overflow, sensor unplug, stale timestamp, ADC clipping or range, not silently repeat data. Ring overflow creates sequence gap, not fake samples. No tool has actuation authority.

## 6. Bounded compute and timing budget
Host measured sizes: Raw 104 B, Cal 72 B, Out 112 B, packet 108 B (C ABI host only). Code no malloc; 6 channel loops, <=6 signed 64-bit multiplies/divides with bounded inputs, at most 832 CRC bit iterations (104 bytes). Max |raw*gain| <= 2.363e15 < int64 max; operate in int64 before bounds; truncation residual <1 native unit, add to bound. For invalid samples zero is not usable.
Illustrative MCU SRAM budgets (not measured, verify map and stack): 16 frame packet ring=1728 B; 16 raw frames=1664 B; cal/output 184 B; protocol state + workspace 2 KiB; optional 800 Hz vibration fixed 80 samples x3x2=480 B; driver buffers 4 KiB; USB stack 16 KiB reserved; stack 8 KiB; remaining >=16 KiB reserve even before M07 runtime? On Pico2 520 KiB, allocate generous 64 KiB prototype budget; do not assert actual footprint. On STM32 32 KiB, trim USB/driver buffers/reassess stack, memory map required. Flash target <=128 KiB bridge excluding bootloader/vendor stack, unmeasured; choose board with margin.
Wire 108 x 100 = 10,800 B/s payload (86.4 kbit/s) >115200 8N1 useful ~11,520 B/s almost saturated; USB CDC preferred, alternatively 230400+ baud with measured margins. USB stall must not block sample validity; use bounded ring and gap reporting. Logging 38.88 MB/h decimal (without metadata/CSV expansion), SD/PC storage separately. 
Host benchmark includes calibration+CRC 200,000 frames 5 runs (x86_64 GCC O3); ~1.2 us per frame host CPU, no target WCET claim. MCU target <1 ms per 10 ms cadence for acquisition processing, with measured 99.9th and worst-case under driver/interrupt/USB stress, no drops over 30 minutes (or explicit fail). Clock budget 150 MHz x 1 ms = 150k cycles allowance, not predicted achieved cycles; use timer/DWT or GPIO scope measurement. 
Rapid physics propagation remains conventional C fixed-point/float with bounded dimensions. Estimator error covariance: do not naïvely quantize covariance; PSD via square-root/UD/Cholesky, checks and fallback to conservative interval; near singular or invalid covariance -> unknown, preserve previous epoch. Mission 07 exact fixed-point scalar parity is not proof for physical model. 
Energy/memory on board/FPGA measured only after hardware build. Slow UI event display cut updates 298 to 38 in the synthetic trace, but all observations processed; no claim reduced sensor energy, real-time fault latency or SNN advantage.

## 7. Hardware gates and evolution
A0 qualified safety review and document equipment. A1 bench with motor disconnected: MCU sensor emulator, USB framing, timestamps, error masks, independently calibrated reference. A2 sensor board and stationary motor deenergized; verify component ratings. A3 supervised low-voltage, guarded single motor, passive data only; compare reference, safety cutoff and manual reset (hardware independent of PC). A4 multi-session approved excitation and holdout measurements; freeze commissioning. A5 supervised reversible non-destructive perturbations only. No fault creation by unsafe overload, blocked shaft, overheating, damaged insulation or bypassed guards. 
Migration: C interface and HAL on Pico SDK; same byte-level tests; static allocation and timing instrumentation. Then STM32 high-bandwidth analog proof or Pico 2 PIO optional accelerators. FPGA first implement bounded timestamp/packet and sparse feature/event pipeline, compare optimized C baseline, count LUT/BRAM/DSP and timing after synthesis. Dedicated processor only after measured workloads: deterministic event queue, local state SRAM, configurable MAC/interval operations, no implicit authorization; reproduce C int semantics and worst-case burst handling, compare sustained and peak energy on actual boards at equal accuracy and latency. LIF/spiking may compete for optional sparse sequence/readout if accuracy, coverage, latency, area and energy beat tuned conventional counterpart; historical NeuroCore P4 spike agreement 56.4% and P8 covariance failures are reasons not to assume benefit. Keep calibration, CRC, integrator, policy, covariance and protection conventional. 
