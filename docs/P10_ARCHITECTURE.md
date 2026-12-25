# P10 architecture and digital-twin report

P10 separates physical state, sensor observations, operating commands, and
fault ground truth. The DC motor twin uses a four-state RK4 model:

- armature current;
- angular velocity;
- shaft angle;
- temperature.

P10 does not claim real motor or hardware validation.
