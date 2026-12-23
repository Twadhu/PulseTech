# Reuse and origin

NeuroSafe source revision `c2ee417b2f8ab8ccd947071215d9a1b6bd770726` was inspected and left unchanged.

- Neural algorithms, bounded learning, calibration, context/checkpoint concepts, and SafetyGate patterns were adapted in the separate NeuroCore repository. MachinePulse imports that package and contains no second brain implementation.
- `machinepulse_studio/process.py` adapts NeuroSafe Studio's narrow process ownership, argument-array validation, output draining, and no-system-wide-kill rules. The WSL PGID wrapper was simplified for this checkpoint; owned process handles are used for cleanup.
- `machinepulse_studio/backend.py` follows the existing asynchronous backend and actual-telemetry pattern but uses the local MachinePulse Edge pipeline rather than robot or EEG companions.
- The ROS package reuses the concepts of isolated launch management, a ROS/Gazebo bridge, telemetry, emergency-stop communication, deterministic seeds, and a separate workspace. No robot collision, wheelchair, EEG, or motion-command rules were copied.

The MIT license and original copyright are preserved. See NeuroCore `docs/ORIGIN.md` for the neural module mapping.
