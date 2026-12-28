# MachinePulse AI 2.0 | PulseTech

**Physical intelligence for industrial electric-drive diagnostics.** A research prototype that combines commissioned motor physics, evidence-based diagnosis, explicitly uncertain decisions and protected learning. Developed for P-Innovation 2027 at PTIT.

## Try the competition edition

[Download Studio 2.0 UMIL](https://github.com/Twadhu/PulseTech/releases/download/studio2-umil-competition-20261228/MachinePulse_Studio2_UMIL_Competition_Package.zip) · [Judge quick start (PDF)](https://github.com/Twadhu/PulseTech/releases/download/studio2-umil-competition-20261228/MachinePulse_UMIL_Judge_Quick_Start.pdf) · [Release and checksums](https://github.com/Twadhu/PulseTech/releases/tag/studio2-umil-competition-20261228) · [Offline Windows wheels](https://github.com/Twadhu/PulseTech/releases/tag/studio2-umil-offline-wheels-20261228)

Extract into a new folder. With Python 3.10+ installed, run `Setup_MachinePulse_UMIL.bat`, then `Start_MachinePulse_UMIL.bat`. Open http://127.0.0.1:8767. Replay needs no numerical libraries. For new simulations, use 64-bit Python 3.12, extract the separate wheelhouse into `wheelhouse/`, run `Install_UMIL_Offline.bat` and `Warmup_UMIL.bat`. Python itself is not included. Windows UMIL installation remains to be accepted on a physical Windows PC.

![Actual Studio 2.0 UMIL Linux host screenshot, showing live computation on simulated records](MachinePulse_UMIL_Live_Screenshot.webp)

*Actual running software. The result is derived from simulated observations, not a physical motor.*

## What works today

- Corrected P11 digital twin with motor parameters, residuals and observation uncertainty.
- Independent protected reference and adaptive shadow; judge-selected synthetic challenge and evidence journal.
- UMIL versioned adapter with 20 archived demos, 12 contract examples, 11 original figures, 7 archive categories; optional isolated live simulated numerical jobs and explicit timeouts/refusals.
- Public recorded motor speed prediction (not physical fault diagnosis).
- Research evidence center and proposed low-voltage motor bench.

```mermaid
flowchart LR
  S[Simulated or recorded observations] --> A[Acquisition and quality]
  A --> P[Physical state and frozen reference]
  P --> E[Evidence and uncertainty]
  E --> U[UMIL research adapter]
  E --> D[Advisory decision]
  U --> D
  E --> M[Shadow memory]
  M -. external maintenance approval .-> F[Protected reference policy]
  D --> J[Evidence journal and Studio]
```

No physical actuator command, automatic reference promotion or safety certification. A high conditional model share is not a guarantee of accuracy.

## Evidence, including failures

The original UMIL integration report documents **39 product/integration tests**, **31 original UMIL tests** and **18 browser checks** on Linux. Representative live calculation matched stored semantic results; f5 remained a wrong by-place answer under the original evaluator. A one-second job refused explicitly. Prior two-fault pilot made 43 strict errors in 150 dual-fault simulations. Mission 05 Round 2 met 9/13 goals, not all. Closure and earlier neural candidates missed targets. These are not industrial reliability measurements. See [verification](https://github.com/Twadhu/PulseTech/releases/download/studio2-umil-competition-20261228/MachinePulse_UMIL_Verification.md).

## Code and research

The default branch is an entry point, not a merged runtime tree. The frozen product is the ZIP in the [competition release](https://github.com/Twadhu/PulseTech/releases/tag/studio2-umil-competition-20261228) (source and launchers included), backed by [PR #28](https://github.com/Twadhu/PulseTech/pull/28). The frozen UMIL source and results are in [PR #27](https://github.com/Twadhu/PulseTech/pull/27). Review [research index](RESEARCH_INDEX.md), [integration matrix](RESEARCH_INTEGRATION_MATRIX.json), [architecture](SYSTEM_ARCHITECTURE.md), [development guide](DEVELOPMENT_GUIDE.md), [verification report](INTEGRATION_VERIFICATION_REPORT.md), [release inventory](VERIFIED_COMPETITION_RELEASE.md) and [engineering roadmap](ENGINEERING_ROADMAP.md).

Our reusable engine is [NeuroCore](https://github.com/Twadhu/NeuroCore). Next: calibrated sensing, protected motor bench, RP2350, host C/C++ parity, then measured MCU and FPGA evaluation. NeuroSafe remains separate.
