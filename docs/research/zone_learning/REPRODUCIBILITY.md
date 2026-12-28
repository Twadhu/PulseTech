# Zone Learning reproduction and evidence status

Master Research Mission 02, supplied as Claude report PDF, code ZIP and aggregate results JSON. All seven original files across the two studies are preserved byte-for-byte. This study is authored simulation evidence; the report discloses that the prior closure study and its original test results were already known to the same author. Fresh seeds were added for confirmation, not independent reproduction by this archive maintainer. The report recommends **not adopting zones as the main engine**. No physical motor, recorded data, embedded device, spiking hardware, measured energy/time or integration is reported.

## Integrity and layout

- Original ZIP has 36 regular files and 45 entries. CRC validation passed; members' SHA-256 and CRC are recorded in the central manifest.
- All 11 per-study JSON files correspond to the aggregate. Five match directly; six have one additional `zone_config` field, equal to the aggregate's top-level `configuration`. All other values match. Both representations remain unchanged.
- The source mirror contains byte-identical source, tests, configs, scripts, README, requirements and preregistration. Original per-study JSON files and figures remain in the complete ZIP; no duplicate extracted outputs are committed. Use the complete ZIP to reproduce.
- No separately supplied Zone integration document was present; see original README and report section 9. The earlier closure guide requires stopping on import mismatch. This branch does not attempt integration.

## Reproduce only in an isolated working directory

From the archive checkout, create a fresh working directory. Obtain the **unchanged** earlier supplied `NeuroCore_Continual_Learning_Code.zip` from the study owner. Its SHA-256 must be `7a8a2bbd7f8e807aca98648f200bbbc616fded8d157bf34c4d684cefc54f73ae` (21,378,230 bytes). It is an external benchmark dependency, not included in this commit, and is not the anchored PR source. Do not substitute a different simulator or mix P11 corrections with the supplied benchmark. The previous input was verified locally, not integrated.

```sh
work="$(mktemp -d)"
unzip 'experiments/zone_learning/Zone_Learning_Code(1).zip' -d "$work"
cd "$work/Zone_Learning_Code"
# Set BENCHMARK_ZIP to the absolute path of the original dependency ZIP.
test -f "$BENCHMARK_ZIP" || exit 1
printf '%s  %s
' '7a8a2bbd7f8e807aca98648f200bbbc616fded8d157bf34c4d684cefc54f73ae' "$BENCHMARK_ZIP" | sha256sum -c || exit 1
mkdir -p benchmark
unzip "$BENCHMARK_ZIP" -d benchmark
test -d benchmark/NeuroCore_Continual_Learning_Code || exit 1
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
# Optional single-seed simulation (not performed during preservation):
python experiments/run.py episodes --seeds 71011 --output results/archive_check_71011.json
```

Original dependency list is preserved at [requirements.txt](../../../experiments/zone_learning/source/requirements.txt): numpy==2.5.3, numba==0.68.1, scipy==1.18.1, matplotlib==3.11.2, pytest==9.1.1. The exact availability/compatibility of the pins is not independently verified. If installation fails, record the failure and stop; do not silently substitute versions or claim reproduction. In our preservation environment, numba and pytest were missing; installed other versions differed. No dependencies installed, no Zone tests or simulation sweeps run. The JSON and report describe original seed sets: dev 101-106, original 60011-60018 / mismatch 61011-61014, fresh 71011-71018 / mismatch 72011-72014. Results marked as added after held-out review are exploratory, as stated in the original report.

No production imports, runtime dependencies, automatic CI benchmarks or changes to other repositories are made here.
