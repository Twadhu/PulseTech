# Provenance

## Source package

The four files supplied for the Closure Learning study are retained unchanged under `originals/`:

- `CONTINUAL_LEARNING_INTEGRATION_GUIDE (1).md`
- `continual_learning_results (1).json`
- `NeuroCore_Continual_Learning_Code (1).zip`
- `NeuroCore_Continual_Learning_Research_Report (1).pdf`

The source ZIP was CRC-checked and extracted without changing its members. Its internal `INTEGRATION_MANIFEST.json` lists 40 files; all 40 SHA-256 values matched the extracted files during this task. The extraction contains those 40 files plus the manifest. `SHA256SUMS` records hashes for the four originals and all extracted files.

The repository's system Git configuration enables `core.autocrlf`. The package-local `.gitattributes` sets `-text` recursively so staging and checkout preserve the original and extracted bytes without changing global Git settings.

## Results and claims

The report PDF was checked against the supplied results JSON. The README records the principal reported results, including every failed acceptance target, the model-mismatch false-alarm result, the temporary-rub outcomes, and the new-context assimilation limitation. The report explicitly labels the study as simulation-only.

## Test-history distinction

A prior local validation was reported as 40/40 matching manifest hashes and 15 passing standalone tests. The 40 manifest hashes were independently rechecked for this archive. The 15 tests were not rerun for this task, and no original test log was supplied; they remain historical, user-reported evidence only.

No full research sweep or new scientific experiment was run for this preservation archive. No production module was changed.

## Licensing

The extracted code package includes its own MIT license. No separate license for the report and results was identified, so the code license is not extended to those materials by this archive.
