# Certified Adaptive Intelligence and Mathematical Memory Dynamics

**Research Mission 03 - preservation archive**

> Partial mathematical advance; synthetic evidence only; no production integration or physical validation.

## Scientific summary

The study develops budget-labeled witness reachability (BLWR), drift-corrected quorum witnesses (DCQ), a prefix-sum drift certificate, and lower bounds on identifiability and memory. These are conditional results in the stated models, not claims of globally novel mathematics.

The report's independent synthetic falsification pilot found:

- BLWR exact had 0% observed nominal false alarms, but 95.71% of healthy frames were UNKNOWN.
- Gradual-fault missed time was 8.19% for BLWR exact versus 1.87% for the matched Huber point estimator. The preregistered relative-improvement target failed (-338.46%).
- BLWR exact cause scoring was 93.44% over significant-fault frames, but the synthetic sensor design deliberately provides favorable cancellation and does not establish superiority under unknown physical coupling.
- The narrow model failed under mismatch: 99.35% missed fault time and observed containment violations. Broadening the envelope reduced these failures but worsened nominal availability and missed time.
- Cap pressure was not exercised; unseen-context transfer was not tested. No physical, embedded, spiking, or measured-energy validation was performed.

The report's conclusion is that the monitor does not demonstrate a diagnostic advance over matched conventional estimators and is not a deployment candidate. Preserve its negative results and failed acceptance criteria alongside its mathematical work.

## Archive layout

- `originals/` contains the six supplied files, byte-for-byte.
- `extracted/` contains the 20 regular files from the source code ZIP, without generated Python bytecode.
- `.gitattributes` disables line-ending conversion so archival bytes remain recoverable on Windows checkouts.
- `SHA256SUMS.txt` covers every file under `originals/` and `extracted/`, plus `.gitattributes`. It intentionally excludes this README, `PROVENANCE.md`, and itself.

`PROVENANCE.md` records source paths, file mapping, integrity exceptions, and the provenance of earlier verification. The supplied manifest is preserved unchanged under `originals/`.

## Integrity and reproduction

The source ZIP passed CRC validation and safe-path/symlink checks. Its 19 internal checksum entries matched. The standalone results JSON matched its copy in the ZIP. The supplied top-level manifest has one disclosed exception: it expects PDF SHA-256 `4ef52eeff8455f850ccd4c95e25b19d8a2bd49cafc8d5b8e096198b4befce8f5`, while the supplied 20-page report PDF hashes to `566ee07d02d44ce2809b1bc311af21a13cd001568864c73e7dfc443192876741`. The PDF is preserved as received; neither it nor the original manifest was changed.

Historical validation from the earlier preservation session (not rerun for this archive) reports:

- `python code/verify_math.py`: passed 160 exact-box cases, 1,000 exhaustive reachability cases, 220 separation cases, and 500 compression-loss cases.
- `python code/verify_width_and_limits.py`: passed 1,000 quorum-width cases and 2,501 triangle-bound cases.

These are mathematical verification checks, not evidence of physical performance. No dependency environment or package versions were recorded with that earlier validation.

No `LICENSE`, `COPYING`, or `NOTICE` was supplied. The archive does not grant or imply a new license. This is a research record, not production code.
