# Provenance

## Source package

All seven supplied files are preserved unchanged under `originals/`:

- `Active_Physical_Intelligence_Research_Report.pdf`
- `active-physical-intelligence_source.zip`
- `experimental_results.json`
- `GITHUB_INTEGRATION.md`
- `mathematical_verification_scripts.zip`
- `report_markdown_with_figures.zip`
- `REPRODUCE.md`

The source archive was extracted into `extracted/source/active-physical-intelligence/`, the separate mathematical archive into `extracted/mathematical_verification/`, and the report/figures archive into `extracted/report_assets/`. The two mathematical scripts are byte-identical to the copies in the source ZIP. The extracted files are retained separately; duplicate original guides and result files are not collapsed or rewritten.

All ZIP CRC checks passed. Archive paths were checked for traversal and symlinks; no executable-mode entries or unexpected executable binary types were found. The source scripts were inspected for external or destructive behavior. The supplied report PDF was checked against the report Markdown and experiment results before summarizing its claims.

The repository's system Git configuration enables `core.autocrlf`. The package-local `.gitattributes` sets `-text` recursively so staging and checkout preserve all original and extracted bytes without changing global Git settings.

## Results mapping and scientific scope

The standalone results JSON contains the four consolidated sections `round1`, `round2`, `follow_up`, and `exact_rank`. Each section was compared semantically to its corresponding source-archive JSON; all matched. In particular, the external `round2` object equals the embedded `results/experimental_results.json`. The report claims summarized in `README.md` were checked against the PDF tables/text and JSON; round-one failures and post-round-two follow-ups remain distinguished.

The report and source characterize the work as simulation-only. The certificate depends on the stated model, noise, experiment menu, and other assumptions; the package does not include real-motor validation. No explicit package license was found.

## Reproducibility record

The project requirements were installed in disposable environments, not global Python. Windows used Python 3.13; WSL Ubuntu 24.04 used Python 3.12.3 because Python 3.13 was unavailable there. Direct package versions in both environments were NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, SymPy 1.14.0, Matplotlib 3.11.2, and pytest 9.1.1.

Validation commands and outcomes:

- `python verify/symbolic.py` — exit 0; 11 symbolic checks passed.
- `python verify/exact_rank.py` — exit 0; run against an isolated scratch copy so the preserved `results/exact_rank.json` could not be overwritten. Generated JSON matched the preserved result.
- `python -m pytest -q -p no:cacheprovider tests` — exit 0; 40 tests passed in 37.91 seconds.
- `python experiments/run.py --seeds 5001:5002 --output <temporary-path>` on Windows — exit 1; multiprocessing could not pickle the script's lambda initializer. No source files were changed.
- The same representative command in WSL — exit 0; the output reported suite `main`, seeds `[5001, 5002]`, and 256 result rows. Its JSON was written outside this archive at `/mnt/c/wsl_claude_temp/seed5001-5002.json`.

The representative run is a two-seed sample, not a full benchmark sweep. The Linux reproduction used Python 3.12.3 rather than 3.13; the Windows multiprocessing failure remains a portability limitation.
