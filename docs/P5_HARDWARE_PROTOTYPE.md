# P5 inexpensive neuromorphic hardware prototype

## No-purchase status

This is an architecture and test plan only. No components are purchased.

## BOM-level concept

| Block | Candidate | Estimated cost | Rationale |
|---|---|---:|---|
| MCU | STM32G4 or RP2350 | $8-$25 | sensor capture, debug, event router |
| FPGA | Lattice iCE40UP5K or Altera Cyclone IV board | $20-$60 | sparse digital event core |
| Analog front end | precision instrumentation amplifier | $3-$12 | vibration/current input |
| ADC | ADS1115 or MCP3208 | $5-$20 | 16/12-bit sampled channels |
| Memory | PSRAM 8-32 MB or FRAM 1-16 MB | $5-$20 | context and replay checkpoints |
| Timing | 20-40 MHz crystal/clock | $2-$5 | deterministic event timestamps |
| Interface | USB-C UART/JTAG plus isolated boundary | $5-$15 | measurement and recovery |
| Power | 5V to 3.3V, decoupling and fuse | $5-$15 | bench safety |
| Estimated prototype | | $48-$172 | no enclosure, tools, or sensor fixtures |

Alternative parts: ESP32-S3, STM32H7, Gowin GW1N, ADC3663, AT24C512, TC7.
All estimates require local supplier confirmation and are not purchase quotes.

## Wiring architecture

```mermaid
flowchart LR
    V[Vibration ADC] --> E[Event encoder]
    C[Motor current ADC] --> E
    T[Temperature ADC] --> E
    S[Speed encoder] --> E
    E --> R[Event router]
    R --> N[Neural processing core]
    N --> M[Synaptic memory]
    R --> L[Learning controller]
    L --> M
    N --> U[USB/UART debug]
    M --> U
    U --> H[Host replay/checkpoint]
```

## Implementation phases

- MCU-assisted fixed-point digital baseline.
- iCE40 sparse recurrent event core.
- analog leaky-integrator candidate for a single population.
- hybrid FPGA event router plus analog population.

## Test plan

1. replay recorded CWRU/Paderborn windows from the host;
2. compare float, fixed-point, sparse, and event counts;
3. inject clock jitter and missing sensor frames;
4. measure latency and power with a bench meter;
5. verify that learning never changes the SafetyGate;
6. report no hardware readiness until repeatable physical replay passes.
