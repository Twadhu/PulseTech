# Closure Learning research archive

This is a preservation-only archive of the supplied Closure Learning study. It does not integrate the prototype into PulseTech or NeuroCore production code.

## Contents

- `originals/` preserves the four supplied files byte-for-byte.
- `extracted/code/NeuroCore_Continual_Learning_Code/` contains the complete source ZIP extraction, including its internal integration manifest, documentation, configuration, scripts, and results.
- `.gitattributes` disables Git text conversion within this archive so Git's system `core.autocrlf` setting cannot alter preserved source bytes.
- `PROVENANCE.md` records package validation and the origin of prior test claims.
- `SHA256SUMS` covers the original files and extracted source files.

## Evidence and limitations

The research report and results JSON describe simulations, not physical-machine trials:

- Lifetime healthy false alarms were 1.30%; the study's `<5%` target was met.
- Matched 20-minute episodes missed 13.07% of fault time; the `<40%` target was met.
- Gradual-fault missed time improved by about 20%, short of the 25% target.
- Cooling-loss median detection latency improved from 458 s to 360 s, about 21.4%; both the 25% reduction target and the 357 s maximum target were missed.
- Exact isolation increased by 6 of 600 episodes, while confident wrong causes increased by 1 of 600; the “no more wrong causes” target was missed.
- Under model mismatch, healthy false alarms rose to 10.91%, above the 5% target.
- Gradual-fault assimilation was 2.20% when contexts were revisited. This does not remove the central limitation: before a return to a known context, up to 82% of a sudden fault coincident with a new context could be held as healthy. A fault confined to one context from its first visit is not identifiable by this method.
- For a temporary rub of about seven minutes, the report records 39 insufficient verdicts and one wrong verdict. Restarting at a context jump reduced false alarms in that case from 39% to 2%.

These are study-reported simulation results, not independent evidence of field performance or universal fault-detection guarantees. The work builds on the earlier Anchored Diagnosis study; this archive does not replace or alter that work.

## Validation provenance

The internal manifest's 40 listed source files were independently checked against their SHA-256 entries for this archive. A previous local validation was reported as 15 passing standalone tests; those tests were not rerun for this preservation task, and the original test log was not among the supplied files. See `PROVENANCE.md`.

The code archive contains an MIT license. That notice is preserved with the code; it is not treated as a license for the separate report or experimental results.
