# Provenance: Open-World Causal Physical Intelligence

## Identity and source

- Study: *Open-World Causal Physical Intelligence*
- Mission: Claude Research Mission 05, as identified by the supplied report and research request. The report is dated 26 December 2026; its human authorship was not independently authenticated.
- Source directory: `C:\Users\My PC\OneDrive\Documents\Kimi\Workspaces\PulseTech\incoming\independent_research`
- Source files were locally accessible. No incoming file was moved, renamed, or edited.
- The original ZIP contains a top-level `open_world_causal_intelligence/` directory. Its contents are retained beneath `extracted/`.

## Original-to-archive mapping

| Supplied original | Archive path | Extracted counterpart |
|---|---|---|
| `Open_World_Causal_Intelligence_Research_Report.pdf` | `originals/Open_World_Causal_Intelligence_Research_Report.pdf` | No separate PDF extraction |
| `Open_World_Causal_Intelligence_Research_Report.md` | `originals/Open_World_Causal_Intelligence_Research_Report.md` | No byte-identical full-report copy exists in the source ZIP |
| `Open_World_Causal_Intelligence_Code.zip` | `originals/Open_World_Causal_Intelligence_Code.zip` | 69 regular members under `extracted/open_world_causal_intelligence/` |
| `open_world_causal_results.json` | `originals/open_world_causal_results.json` | Byte-identical `extracted/open_world_causal_intelligence/results/open_world_causal_results.json` |
| `preregistered_configuration.json` | `originals/preregistered_configuration.json` | Byte-identical `extracted/open_world_causal_intelligence/configs/preregistered.json` |
| `GITHUB_INTEGRATION_GUIDE (2).md` | `originals/GITHUB_INTEGRATION_GUIDE (2).md` | Matching guide is in the ZIP's `docs/` directory |
| `REPRODUCE (1).md` | `originals/REPRODUCE (1).md` | Matching instructions are in the ZIP's `docs/REPRODUCE.md` |
| `COUNTEREXAMPLES.md` | `originals/COUNTEREXAMPLES.md` | Matching file is in the ZIP's `docs/` directory |
| `EQUATION_CATALOG.md` | `originals/EQUATION_CATALOG.md` | Matching file is in the ZIP's `docs/` directory |
| `NOVELTY_MATRIX.md` | `originals/NOVELTY_MATRIX.md` | Matching file is in the ZIP's `docs/` directory |
| `SHA256SUMS (1).txt` | `originals/SHA256SUMS (1).txt` | Supplied manifest, preserved unchanged |

## Integrity and manifest findings

- Source ZIP CRC: passed; 69 regular files; unsafe paths and symlinks: none found.
- Supplied 19-entry manifest: 18 hashes match. The remaining `verification/README.md` file is absent from the ZIP and the searched incoming/Downloads locations. It is reported as missing and was not fabricated.
- Manifest path aliases are documented: `REPRODUCE.md` resolves to `docs/REPRODUCE.md`; `figures/` resolves to `results/figures/`; `verification/*.py` resolves to `verify/`; and the verification JSON outputs resolve to `results/`.
- The guide hash matches `GITHUB_INTEGRATION_GUIDE (2).md` and the ZIP's `docs/GITHUB_INTEGRATION_GUIDE.md`, not the unrelated unsuffixed guide in the incoming directory.
- Standalone results JSON and preregistered configuration are byte-identical to the ZIP copies.
- Research PDF: 12 pages; its title and extracted text correspond to the supplied Markdown report.
- No credentials, private keys, symlinks, or executable binaries were found. `experiments/full.sh` is a supplied shell benchmark launcher; it was reviewed and not run because it launches the large benchmark sweep.
- The staged whitespace check reports trailing spaces in three supplied source/log lines. They were retained unchanged as part of the scientific record; the new archive documentation has no trailing whitespace.
- No `LICENSE`, `COPYING`, or `NOTICE` or explicit redistribution license was present. Publication permission is the user's authorization for this preservation mission; no license is added.

## Reproducibility record

Environment used for newly executed checks: Python 3.13.3; NumPy 2.5.3; SciPy 1.18.1; Numba 0.68.1; SymPy 1.14.0; Matplotlib 3.11.2; pytest 9.1.1.

Newly executed:

- `python -m pytest -q -p no:cacheprovider tests`: 9 passed.
- `python verify/theorems.py`: passed, including the upper-noise-bound counterexample.
- `python verify/geometry.py`: passed.
- The output JSONs written by verification scripts in an initial temporary extraction were not treated as originals. A fresh extraction from the untouched source ZIP was made afterward; the original ZIP's result files and all inputs remain unchanged.

The command `python experiments/run.py --seeds 7001:7001 --methods falsify,closed --workers 1 --output <temporary-path>\one.json` initially failed on Windows (exit code 1) because its multiprocessing initializer is a lambda that Windows spawn mode cannot pickle. A direct, single-process attempt to call `job((7001, "a", ["known", "development", "held-out"], ["falsify", "closed"], set()))` then ran for more than 11 CPU minutes and was stopped as impractical; it emitted runtime warnings for divide-by-zero `log`, invalid `slogdet`, and invalid `sqrt`, and produced no comparison result. No large sweep was run.

A bounded representative check used the same `job()` implementation for seed 7001, world A, and the single `healthy` family, with methods `falsify,closed`: `job((7001, "a", ["known", "development", "held-out"], ["falsify", "closed"], {"healthy"}))`. It completed in 23.8 seconds (exit code 0), produced five rows, and `python experiments/compare.py <temporary-path>\healthy_7001.json results/full/a_7001.json` found five common episodes with zero verdict/step differences (exit code 0). The generated comparison input was kept outside the archive in a temporary directory. This Windows workaround changes neither the algorithm nor stored results.

The supplied Mission 05 report's four noise-bound correction results are author-reported evidence, not newly rerun 400-per-side experiments in this mission. The correction is also preserved as counterexample C6 and equation E14 in the supplied `COUNTEREXAMPLES.md` and `EQUATION_CATALOG.md`. See `ERRATUM_MISSION04_NOISE_BOUND.md`.
