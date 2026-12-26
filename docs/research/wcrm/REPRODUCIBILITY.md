# WCRM reproduction and evidence status

Original files were generated in Master Research Mission 01 in this conversation, and preserved byte-for-byte. The PDF is the original 26-page rendered paper; the Markdown is the original editable mathematical source. The verification script requires Python 3 standard library only (fractions, random, json, pathlib). It is NOT a motor diagnostic or hardware benchmark.

From the repository root, reproduce in a fresh temporary directory, because the script writes its JSON alongside itself:

```sh
work="$(mktemp -d)"
cp experiments/wcrm/wcrm_verification.py "$work/"
python3 "$work/wcrm_verification.py"
cmp "$work/wcrm_verification_results.json" reports/wcrm/wcrm_verification_results.json
```

This exact replay was run during preservation and `cmp` returned 0. The 4,500 algebra cases (plus worked-example checks) are independent of motor simulation and do not establish the physical envelope or a deployed assurance. No new run replaced the archived result. Do not run the script in the version-controlled original directory if you want to preserve source/result bytes unchanged.

See the paper for the proposed evaluation (not run), hardware estimates (not measured), proof assumptions and counterexamples. Refer to the central manifest for hashes. No NeuroCore, MachinePulse or NeuroSafe integration has been performed.
