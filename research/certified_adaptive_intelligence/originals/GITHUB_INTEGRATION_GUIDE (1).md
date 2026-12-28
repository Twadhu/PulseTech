# Future GitHub research preservation guide (not executed)

No repositories have been modified. No branch, commit, push, or PR is implied. Do not touch NeuroCore, NeuroSafe or ongoing Copilot work. This package is a standalone, non-production study. The user must separately authorize archive publication.

Repository: https://github.com/Twadhu/PulseTech

Before selecting a branch, verify the current remote default branch, current PRs and their heads, and check whether another agent has already archived the same study. Never reuse or overwrite a historical archive branch. Base a dedicated future archive branch on a freshly verified remote default-branch commit, without merging experiments into it. Consult the current research owner for branch naming to avoid collisions.

Proposed layout (subject to approval):
- docs/research/certified_adaptive_intelligence/: paper markdown, catalog, assumptions, novelty matrix, provenance, README, guide
- experiments/certified_adaptive_intelligence/: reference scripts and preregistration
- reports/certified_adaptive_intelligence/: PDF, immutable result JSONs, verification JSON, manifests

Preserve the byte-identical originals, validate the SHA-256 manifests, and add an archive index entry clearly labeled **partial mathematical advance; failed diagnostic improvement target; synthetic only; no production integration**. If a draft PR is approved, verify the diff contains only archive paths and that all files are within GitHub limits. No main modification or merge. Never use this archive to replace existing WCRM, Zone, Closure or anchored results.

Future implementation, if separately approved:
- NeuroCore: generic ordered interval primitives, timestamped budget states, optional bounded outer approximation, checkpoint/replay and deterministic integer tests. No industrial defaults or EEG weights. No unnecessary dependencies.
- MachinePulse: context commissioning, physical observation mapping and error budget, conditional verdicts, independent conservative safety policy; conventional and neural estimators shadow-only.
- NeuroSafe unchanged.
- Resolve the normal-availability and mismatch falsification results before accepting any production algorithm. Obtain original matched comparators and independent physical evidence. No automatic compensation/actuation authority.
