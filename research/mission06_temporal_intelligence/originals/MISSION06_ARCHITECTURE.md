# Mission 06: architecture

One motor, one engine, one memory. Nothing in this package moves an actuator. Every experiment is a proposal for a person.

```
 readings ──► Watcher ──────────────► advisory stop            (no hypothesis is known here)
    │            │ witnesses disagree: heating proposals are withheld
    ▼            ▼
 Data ──► Engine ──► Belief ──► claims ──► statement           (healthy, qualified, known, open, localised, pair, outside, ambiguous)
 (one clock)  │         │
              │         └──► Planner ──► authorised ──► proposal to a person ──► next record
              └── adaptive list: level one, then children of the best four causes
 estimate of the visit ──► CausalMemory ──► provisional | fault | unresolved ──► request for inspection
                                    ▲
                    person: sound / faulty / repaired  (the only writer of verified knowledge)
```

| part | file | job | not its job |
|---|---|---|---|
| physics with ports | `src/tempo/ports.py` | prediction, sensitivities, influence of an unknown course at 9 motor places and 2 of the surroundings; five time operators as covariances | naming faults |
| diagnosis | `src/tempo/engine.py` | evidence of every hypothesis from all records of the session on one clock; list management | permissions |
| statement, planner | `src/tempo/investigate.py` | e-value gates, same-place gate, wide margin for a listed cause beside an unknown law; next experiment | stopping for safety |
| safety | `src/tempo/safety.py` | `authorised` (what may be proposed), `Watcher` (advisory stop, two witnesses), `cold_check` | diagnosis |
| memory over visits | `src/tempo/memory.py` | six layers, presence histories, requests for inspection | writing verified knowledge without a person |
| simulators, families | `world_ab.py`, `world_c.py`, `mechanisms.py`, `families_*.py`, `bench.py` | truth side, evaluation only | never imported by the parts above (tested) |

## Where each thing is kept

| layer | example | life | written by |
|---|---|---|---|
| commissioned | anchor mean and covariance | for ever | commissioning |
| verified, per context | friction 6 % higher with product B | until the next verified event | inspection |
| provisional | cooling 8 % lower in context 2, seen five times | until inspected, contradicted or repaired | visits |
| short-term | winding temperature, follower states, process courses | one session | engine, watcher |
| fault evidence | presence histories with weights and size | until repaired | visits |
| events | sound, faulty, repaired | for ever | people |
| unresolved | visit that no history explains; healthy context against context-locked fault | until an event | visits |

## Mechanisms that did the work, and what they rest on

* **Processes at places instead of formulas for faults.** 52 noise variants cover every place with every time operator. They replace a growing library of waveforms.
* **Expansion around the process.** The evidence of a process is computed at its own course. Expanding around "no process" rejected true load steps.
* **Error of a sensor acts after the signal.** The input of a sensor's law is the signal before its own error. Before this was respected, a slow sensor was called a warmer room.
* **Material clause.** An unknown change counts as a fault only from half the declared size on. This rests on the declared sizes, an engineering decision, not a discovery.
* **Same-place gate.** A listed cause is named only if an unknown law at the same place is clearly less likely.
* **Verified writes only.** Rests on people inspecting; without them the verified layer stays at commissioning.

## Reusable in NeuroCore, and specific to the machine

Reusable: `memory.py`, the evidence and gate logic in `investigate.py`, the port-process construction, the separation of witnesses.
Machine specific: `ports.forward` (this motor), port sizes, menu of experiments, envelope, noise constants, thresholds in `Rule`.

## Relation to earlier missions

Anchored Diagnosis supplies the anchor and the material box. Closure Learning supplies the rule that a context effect is learned only against a competing fault; here the competitor is an explicit presence history and adoption needs a verified event. Mission 04 supplies the physics and the menu. Mission 05 supplies the open classes and e-values; its law library remains inside as the *static* operator.
