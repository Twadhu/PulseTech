# P7–NeuroSafe shared-core compatibility contract

## Non-interference decision

P7 does not modify NeuroSafe, CSP/LDA, SafetyGate, wheelchair behavior, or robot control. The shared core is an advisory temporal predictor only. Existing NeuroSafe decisions remain authoritative, and no P7 output is connected to an actuator.

## Identifier mapping

| Shared-core field | NeuroSafe meaning | Isolation rule |
|---|---|---|
| `entity_id` | Stable subject identifier | Required; adapters cannot be shared accidentally across subjects. |
| `context_id` | Declared task/movement context | Required; passive context labels are not causal actions. |
| `session_id` | Acquisition/run identifier | Required; new sessions reset transient state but preserve the subject/context adapter. |
| `timestamp` | Finite acquisition timestamp in a common time base | Must be nondecreasing within a session. |
| `event_id` | Optional movement/event marker | Metadata only; does not authorize action. |
| `sensor_health` | External channel-quality estimate in `[0,1]` | Zero-health values do not train or enter temporal state as observations. |
| `action` | Separately validated efference/movement input, if available | Passive EEG correlations must not be relabeled as causal actions. |

## Concrete interface

```python
from neurocore import EventPredictiveMemory

core = EventPredictiveMemory(
    dimensions=channel_count,
    action_dimensions=0,  # until validated action/efference inputs exist
    action_taps=1,
)

report = core.observe(
    entity_id=subject_id,
    context_id=movement_context,
    session_id=acquisition_session,
    sensory=normalized_channel_frame,
    sensor_health=channel_health,
    timestamp=frame_timestamp,
    event_id=movement_event_id,
    learn=declared_normal_training,
    event_gated=True,
)

fast_prediction = report.predicted
predictive_std = report.predicted_std
surprise = report.surprise
update_applied = report.update_applied
# No control command or SafetyGate override is returned.
```

The core supports multiple timescales, persistent entity/context memory, delayed numerical inputs, predictive uncertainty, fast readouts, bounded local adaptation, asynchronous event ordering, and deterministic checkpoints. Current EMA rates are per event, not variable-`Δt` continuous-time constants.

## Required safety invariants

1. CSP/LDA remains the existing NeuroSafe baseline and is not replaced by P7.
2. SafetyGate retains sole authority over safety decisions; `EventPrediction` has no control-authorization field.
3. Subject and session identifiers are mandatory and isolated according to the table above.
4. P7 uncertainty and surprise are advisory diagnostics, not proof of intention, fault, or safe operation.
5. Zero-health channels cannot update weights or residual variance and cannot inject raw dropout values into temporal state.
6. Online learning is bounded, residual-based, deterministic, and disabled unless explicitly declared for the current data.
7. Checkpoints include subject/context/session state and must be stored with appropriate subject-data protections.
8. Any future actuator connection requires a separate validation branch, hazard analysis, and SafetyGate integration review.
9. Passive EEG/physical recordings cannot be presented as causal action-effect evidence.

## Executable compatibility evidence

`NeuroCore-P7/tests/test_physical_intelligence.py` verifies:

- independent subject adapters and session-local temporal state;
- no control-authorization output;
- movement event/timestamp propagation and rejection of backwards timestamps;
- checkpoint preservation of asynchronous session state;
- health-masked learning and prediction-only dropout propagation;
- deterministic JSON checkpoint restoration.

The restored NeuroSafe repository remains on `feature/p3-temporal-neural-perception` at `4dbe90878cef349a34aab176063489ffa300d3b5`. Its regression result is reported separately in the final P7 report; no NeuroSafe files were changed by P7.
