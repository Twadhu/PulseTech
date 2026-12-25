# P10 reliability and failure injection

Required checks include malformed packets, duplicate/out-of-order sequences,
NaN/Inf values, sensor dropout, database interruption, context transitions,
long-duration replay and repeated startup/shutdown.

The P10 suite currently covers duplicate/out-of-order packets, NaN-prone
digital-twin state, missing sensor replay and SQLite P9 experiment persistence.
