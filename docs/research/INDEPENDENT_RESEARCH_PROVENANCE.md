# Independent research provenance and verification

## Attribution

The integration assignment identifies the independent investigation as conducted by **Claude Sonnet 5.6**. The original report is preserved as [NeuroCore_Independent_Research_Report.pdf](independent/NeuroCore_Independent_Research_Report.pdf). The packaged MIT license carries copyright `2026 Abdullah Faisal Abdo Othman Abbas`.

This record preserves attribution; it does not assert independent scientific novelty or external peer review. The integration review and P11 corrections are repository work built on the exact bases below.

## Original source artifacts

| Artifact | SHA-256 | Preserved repository copy |
|---|---|---|
| `NeuroCore_Independent_Research_Code.zip` | `0d946478449e506c27d3eacab1064b1ba0d93ddd91744d3bfc71f437a194a437` | Source applied through the supplied patches; ZIP not duplicated |
| `NeuroCore_Independent_Research_Report.pdf` | `f02731c0c0a6d7111c35cf0a42b0ea1e9f0b38782e91554194f4b16b9852dce3` | [Report](independent/NeuroCore_Independent_Research_Report.pdf) |
| `research_results.json` | `96c5db891a49bf2067d7f24a337e6a860bc183a2a4ab68eb09f967d52cff1d4e` | [Aggregate results](../../reports/independent/research_results.json) |
| `GITHUB_INTEGRATION_GUIDE.md` | `9cc64b7512126e480e62f9504b7da259e6332a34a3b1f26c9d9814817ed18e3f` | [Guide](independent/GITHUB_INTEGRATION_GUIDE.md) |

The standalone guide and aggregate JSON were byte-identical to their packaged copies. ZIP integrity passed, no unsafe archive paths were found, all 37 manifest file hashes matched, and both patches passed `git apply --check` against their exact bases. A credential/private-key pattern scan returned no matches; this is not a guarantee that no sensitive information exists.

## Exact implementation lineage

| Repository | Base | Preserved implementation commit | Branch |
|---|---|---|---|
| NeuroCore | `d4efad668c08187590be338da40b71bea06e7530` | `ef444a1d25f5911923c93a3e8bfa922c6b21eca3` | `research/independent-anchored-diagnosis` |
| PulseTech | `8246085b2e4ac8978a44e77297030b1abdbf66bf` | `bb5d389a8760828acdbfbb2ae77cf4eadd66a851` | `research/independent-anchored-diagnosis` |
| PulseTech P11 | `4ebdfa30569190d9158ffaff676ef02e1c322a65` | Separate correction commit | `research/p11-physical-model-corrections` |

The NeuroCore commit adds only `src/neurocore/anchored.py` and `tests/test_anchored.py`. The PulseTech implementation commit contains the 35 supplied files. Its only modification of an existing file is `src/machinepulse/industrial/p8_2_information.py`; optional `honor_context=False` preserves historical behavior. Documentation and copied artifacts were added after that implementation commit so the supplied source remains auditable.

No existing research branch was rebased, merged, or overwritten. NeuroSafe was not modified. Existing pull requests were not merged or edited.

## Verification performed

- Complete 15-page PDF extracted and read: 36,403 characters.
- Mathematical review of anchored Gaussian posterior subset marginalization, composite healthy box, coordinate-descent feasibility, MA(1) differenced noise, trajectory information, structural identifiability, and adaptive fault absorption.
- All required runtime dependencies were already installed: NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0, Matplotlib 3.11.2, scikit-learn 1.10.0, and PyWavelets 1.8.0.
- Supplied reproduction verifier: focused NeuroCore tests passed, focused PulseTech tests passed, motor seed `30011` passed, and oscillator seed `20011` passed.
- Reproduction comparison: **0 differences** for motor, oscillator with published loads, and oscillator with corrected loads at tolerance `1e-6`.
- P11 defect script independently rerun on the P11 base; its stored bias, thermal, and mechanical-load numbers reproduced.

The verifier writes experiment outputs to a temporary directory and does not overwrite stored research artifacts. Full historical sweeps were intentionally not repeated.

## Reproduced held-out anchors

Oscillator seed `20011`:

| Configuration | Novel FA | Primary sample miss | Other reported value |
|---|---:|---:|---|
| Previous NeuroCore | 0.027 | 0.649 | — |
| P8.3 | 0.158 | 0.868 | — |
| Anchored | 0.000 | 0.282 | Latency 10.3 samples |

Motor seed `30011`:

| Configuration | False alarms | Fault-sample miss |
|---|---:|---:|
| Anchored main | 0.000 | 0.179 |
| Torque-informed | See stored per-configuration record | 0.125 |
| Residual EWMA | 0.027 | 0.112 |
| RLS baseline | 0.019 | 0.147 |
| NeuroCore adapter | 0.019 | 0.980 |

The independent eight-seed oscillator summary remains `0.001 ± 0.002` novel FA and `0.218 ± 0.062` primary miss for anchored diagnosis. The motor study contains 40 simulated machines and 600 fault episodes: 443 exact verdicts, 152 correct ambiguity sets, 3 wrong verdicts, and 2 undecided. These categories must not be collapsed into “99.5% exact classification accuracy.”

## Limitations and decision

- Decision: **Partial advance**.
- Every anchored-diagnosis result is simulated; no bench motor, field machine, or hardware inference was measured.
- Approximately 179 healthy simulated machine-hours with zero anchored alarms gives only an approximate 95% upper rate bound of `0.017/hour`, not field readiness.
- Cooling loss remains difficult: pooled miss `0.692`, median latency `476.5 s` among the reported detections.
- EWMA can match or outperform anchored diagnosis in raw detection at some operating points. The new mechanism's primary value is physical isolation, ambiguity awareness, and tolerated healthy changes.
- Float32/Q31/Q23/Q15 experiments quantize stored values. They are not complete integer-arithmetic implementations.
- No measured latency, memory footprint on a target MCU, energy, FPGA implementation, neuromorphic advantage, or safe control authorization is claimed.

The next decisive evidence is a preregistered low-voltage bench-motor experiment with independently calibrated sensors, commissioned healthy references, reversible interventions, and untouched held-out trials.
