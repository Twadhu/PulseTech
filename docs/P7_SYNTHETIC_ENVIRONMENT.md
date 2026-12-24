# P7 synthetic physical environment

The synthetic environment has:

- three independent machines;
- nonlinear state transitions;
- delayed velocity-like terms;
- changing load/action inputs;
- gradual degradation after step 180;
- sensor noise;
- per-channel dropout;
- sudden high value at the periodic boundary;
- deterministic replay by seed.

It is independent of neural implementation and provides ground-truth state,
action, condition, and label fields. It is a software replay environment, not
a real physical system.
