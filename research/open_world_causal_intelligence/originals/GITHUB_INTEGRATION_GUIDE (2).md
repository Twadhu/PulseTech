# GitHub integration guide

Nothing was pushed and no existing repository was changed. A person should carry out and review these steps.

## Where it belongs

1. Branch in PulseTech from the branch the team uses as its research base. Copy this folder to `research/open_world_diagnosis/`.
2. Keep it out of production imports. Use a separate environment with `requirements.txt`.
3. Run `python -m pytest -q research/open_world_diagnosis/tests` and `python research/open_world_diagnosis/verify/theorems.py` in their own CI job.
4. Open a draft pull request that says: all evidence is simulated.

## What to take first

| Order | Part | File | Why |
|---|---|---|---|
| 1 | Claim gate: no name without a rejected rival at every other component | `src/openw/policy.py` (`claims`), `src/openw/evidence.py` (`open_classes`) | It lowered confident errors from 8.0% to 5.4% on 8 motors, and it only withholds statements |
| 2 | Open laws and the reference voltmeter in the experiment menu | `src/openw/laws.py`, `policy.menu` | The largest single step: confident errors on unlisted faults fell from 45% (previous greedy) to 9% |
| 3 | Two-witness speed bound | `src/openw/safety.py` | It replaces the fixed encoder margin. It can only remove proposals |
| 4 | Planner | `policy.Falsify` | Not recommended. The plain greedy planner with the same claim rule located more faults (64% against 57%) |

NeuroCore is a sensible place only for an always-on trigger that a new passive record is worth taking. The evidence matrix, the
non-linear fit and the planner run in ordinary floating point on a gateway or workstation.

## Boundaries

* NeuroSafe and SafetyGate are not touched, wrapped or called.
* An experiment is a proposal for a person. No code here can start a motor, and none may be added on this path.
* Limits in `Envelope` belong to a simulated motor. The machine owner sets the real ones, and an independent overspeed and
  overtemperature trip keeps authority.
* Do not merge this physics with the P11 equations.
* Certified adaptive memory is another mission. This package reads a commissioned reference and never updates it.

## Before anyone relies on it

The main target was missed (9.0% confident errors, target below 5%), and with different physics (world B) the method also made 10% confident
errors on known faults. Keep the previous diagnosis for known faults. Add a stop rule for a stalled or overheated motor before any experiment.
