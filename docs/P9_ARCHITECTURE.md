# P9 Industrial Intelligence Workbench architecture

## Layers

1. Equipment and lifecycle contracts.
2. Operating-context state machine.
3. P8 acquisition, signal, storage and diagnostic foundation.
4. P9 experiment store and reproducible baseline runner.
5. Studio overview and workspace snapshot.
6. Diagnostic explanation and uncertainty presentation.
7. Shadow-only future NeuroCore/P7 adapter boundary.

## Data flow

Sensor/source -> ingestion -> sensor health -> context -> signal features ->
baseline/anomaly/diagnostic -> equipment memory -> SQLite -> Studio/report ->
future validated compensation or maintenance review.
