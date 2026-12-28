# Competition demonstration | 5-7 minutes
**MachinePulse AI 2.0 / PulseTech powered by NeuroCore**

## One sentence
MachinePulse is a research system that observes physical machine signals, remembers independently commissioned normal behavior, detects deviations, and knows when it cannot safely identify a cause. It is designed for a small embedded observer and independent protection, not autonomous motor control.

## Before judging
Use laptop, Python 3, NumPy (see requirements). The ZIP has original real DC recordings, hydraulic derived features, fixed results, validated host C reference, and separate HIL fixture. Unzip, then run `python hil.py` and `python demo.py` from source. Open report figures and result JSON offline. No requirement to start ROS/Gazebo, download data, connect power or run Mission06. The table explicitly labels source: SIMULATION, PUBLIC REAL REPLAY, or FUTURE LIVE UNVALIDATED. If physical bench not constructed, explain the wiring block diagram rather than simulate a live device claim.

## Stage 1 (45 s) problem
Ordinary fault labels cannot tell if a new operating behavior is a real fault or a changed load, sensor or environment. We designed a persistent physical reference with uncertainty; it does not accept its own fault predictions as new normal. Initial scope is electric-drive monitoring.

## Stage 2 (90 s) simulation, show source banner
Play the HIL trace. Each sequence is model-generated, not physical data. Normal and approved load or ambient changes remain consistent with the electrical reference. Unknown context abstains. Resistance change produces persistent residual and a **candidate set**; the system cannot uniquely blame a component. Repeated abnormal signals do not change the healthy anchor (show hash). Independent synthetic current-reference disagreement yields CONTRADICTORY_OBSERVATIONS; missing, stale and saturated samples yield INSUFFICIENT_EVIDENCE. Normal-looking readings after a latched deviation show UNVERIFIED_RECOVERY. A separate external fixture receipt clears the latch only after clean samples. The receipt is a demonstration, not production authentication or safety. The runtime outputs no motor commands.

## Stage 3 (60 s) public physical data
Plot 10 held-out recordings from one publicly logged DC motor, no shared commanded-amplitude levels between train and test. Median per-recording speed prediction RMSE 26.77 rpm vs static 121.74 rpm and persistence 605.82 rpm. These logs contain PWM command and measured RPM only, no labels for faults. This is measured-speed prediction, not a diagnosis accuracy claim.
Show the separate ZeMA hydraulic rig test: held-out cooler condition, 489 stable test cycles. With limited measurements, models produced 100% false alarms; richer RF had BA 84.38%, 0% false alarms but 31.25% missed leakage and failed target. Why this matters: adding sensors can help but cannot guarantee identification. We do not hide negative results or abstentions.

## Stage 4 (60 s) engineering
Show low-power guarded DC bench, terminal V/I, encoder speed, housing/ambient temp, optional vibration, Pico 2 observer, independent protection. C fixed-size integer acquisition and CRC tested on host with 10,000 parity cases and deterministic replay. No MCU timing or hardware safety proof. External independent technician controls maintenance and power. Present estimated BOM, and ask for lab support and independent instruments.

## Stage 5 (45 s) close
Our contribution is a provenance-preserving bridge: sensor health and physical uncertainty, a shared evidence contract, protected memory and honest diagnosis. Next step is qualified supervised bench calibration and independent recordings, then deployment and optional FPGA acceleration. No claim of industrial readiness, patent or finished processor.

## Likely questions
Q: Is this AI or just physics? A: Physics constrains observations and diagnoses; NeuroCore owns persistent evidence/memory, future temporal/adaptive modules add bounded intelligence. We use conventional computation where better demonstrated, not forced spiking.
Q: Can it identify any motor fault? A: No. Load and external drag can create exactly identical traces; extra independent measurements or safe approved tests are needed.
Q: Why not claim the 84% as success? A: It failed the preregistered missed-fault limit and is hydraulic pump leakage, not motor-fault validation.
Q: Is this running on a chip? A: Host C code ran; MCU and FPGA design are planned, not tested. We have a concrete bill and protocol.
Q: Is emergency stop controlled by AI? A: No. Independent rated hardware and supervised lab procedures, not the software or its output.
