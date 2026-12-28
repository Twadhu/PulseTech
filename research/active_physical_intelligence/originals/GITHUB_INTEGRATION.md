# GitHub integration guide

Nothing has been pushed, and no existing repository was changed. These steps are for a person to carry out and review.

## Recommended form: a separate, advisory package

1. Create a branch in PulseTech from the branch your team currently treats as its research base.
2. Copy this folder to `research/active_diagnosis/`. Do not copy it into NeuroCore and do not import it from production code.
3. Install `requirements.txt` in a separate environment. The pinned versions may differ from the ones the products use.
4. Run `python -m pytest -q research/active_diagnosis/tests` in its own CI job.
5. Open a draft pull request. State in the description that all evidence is simulated.

## Boundaries that must stay

* NeuroSafe and SafetyGate are not touched, wrapped or called. `Proposal` is plain data with `authorised = False`.
* No code path may turn a `Proposal` into a motor command. A person reads it, and the independent safety controller
  keeps its authority whatever the proposal says.
* `Envelope` limits come from the machine owner. The values in the code belong to a simulated motor.
* The physics here is written from scratch. Do not merge it with the P11 equations. The corrected plant and the anchored
  modules exist on draft pull requests, so check their state before you depend on either.

## Interface to existing work

| This package needs | Possible source |
|---|---|
| time series of voltage, current, speed, housing and room temperature, averaged in bins | existing data acquisition |
| a commissioned reference with covariance | `infer.commission`, or an anchored module once it is merged and exposes a covariance |
| list of allowed experiments, costs, limits | declared by the plant owner |

| It returns | Meaning |
|---|---|
| surviving explanations with probabilities | input for a person, not an alarm |
| next proposed experiment and full plan | advisory |
| pairs marked impossible or blocked | what evidence is missing, for example a reference tachometer |

## Which chooser to use

Use the policy `greedy information`. It solved more cases than `witness` in every suite with a correct answer and is about ten
times faster. Use the witness planner only to report which ambiguity cannot be settled and what evidence is missing.

## Before merging

* Replace the cost points and limits with values from your machine.
* Repeat commissioning on the real motor and check the residual (chi-square per value near 1).
* Check the voltage sensor against a reference. A wrong voltage gain is not on the list of faults and is named as something else.
* Run the laboratory protocol in the report. Do not enable the package for operators before its stop rules have passed.
