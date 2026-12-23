# MachinePulse AI 2.0 — PulseTech

A working, simulation-first foundation for industrial electric-drive monitoring with NeuroCore. It includes a physical motor model, deterministic fault injection, signal features, conventional reference detectors, spiking diagnosis, health trends, a virtual speed sensor, bounded compensation, an independent SafetyGate, local Edge telemetry, a PySide6 Studio, and an optional ROS 2/Gazebo adapter.

This is research software, not a certified machine controller. Hardware mode is disabled.

## Repositories and reproducible dependency

- Team/application repository: `PulseTech`
- Product: MachinePulse AI 2.0
- Intelligence library: `NeuroCore`
- Tested NeuroCore revision: `dfb236b3fecb47489ee3a70411177a7e902630c8`

The dependency is pinned in `pyproject.toml`. For editable development, clone both repositories into the same parent directory.

## Run the fast simulation without Gazebo

From this repository on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ..\NeuroCore
.\.venv\Scripts\python -m pip install -e . --no-deps
.\.venv\Scripts\python -m machinepulse.cli simulate --scenario sensor_dropout --seed 1
```

On Ubuntu:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ../NeuroCore
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m machinepulse.cli simulate --scenario sensor_dropout --seed 1
```

Use `--mode observation` to collect predictions without control output. Add `--output artifacts/telemetry.json` to save actual telemetry.

## Run deterministic experiments

```bash
# Uses ten seeds and all nine supported scenarios.
machinepulse experiment --output-prefix artifacts/foundation

# Smaller example:
machinepulse experiment --scenarios normal mechanical_resistance sensor_dropout --seeds 1 2 3
```

The JSON contains every actual run, aggregate metrics, Git commit, reference-method comparisons, and limitations. The CSV contains one row per run. No training run is used. Results describe only the synthetic Python model.

## Start MachinePulse Studio on Windows

```powershell
scripts\install_machinepulse_studio.ps1
scripts\launch_machinepulse_studio.ps1
```

Or manually:

```powershell
.\.venv\Scripts\python -m pip install "PySide6-Essentials>=6.8,<7"
.\.venv\Scripts\python -m machinepulse_studio
```

Select a scenario and seed, then click **Start simulation**. Pause, Resume, Reset, emergency stop, explicit release, experiment execution, and result export use the same backend. **Launch Gazebo** is optional and requires the WSL setup below. Studio displays no telemetry until the backend produces it.

## Ubuntu / WSL2 ROS 2 setup

The bootstrapper reuses installed Python, ROS 2 Jazzy, Gazebo Harmonic and colcon. It does not install or upgrade system packages.

```bash
bash scripts/bootstrap_machinepulse_wsl.sh
cd ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=74
export ROS_LOCALHOST_ONLY=1
export PYTHONPATH="$PWD/../src:$PWD/../../NeuroCore/src:$PWD/../.venv-wsl/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
ros2 launch machinepulse_ros drive.launch.py
```

Gazebo shows the rotating rotor. Joint position and velocity are Gazebo measurements. Electrical current, voltage, temperature, and vibration are explicitly Python-generated model signals. Telemetry is published on `/machinepulse/telemetry` as JSON.

## Tests

```bash
python -m pip install pytest ruff
pytest -q
ruff check src tests examples
```

The optional Gazebo smoke test must be run only after the ROS environment and bridge are available:

```bash
python scripts/gazebo_smoke.py
```

## Current limits

- The motor is a transparent generic model, not calibrated to a real industrial asset.
- Diagnosis and prognosis are initial testable heuristics plus neuromorphic processing; no superiority or physical energy-saving claim is made.
- RUL and precise failure dates are intentionally absent when evidence is insufficient.
- Online learning and context memory are available in NeuroCore but disabled in the initial MachinePulse experiments.
- Compensation applies only to simulation and is bounded, timed, and independently gated.
- Real hardware drivers, custom electronics, cloud services, and autonomous physical control are not implemented.
- Gazebo integration requires a working local installation; source-only validation is not evidence of simulator runtime success.

See `docs/ARCHITECTURE.md` and `docs/ORIGIN.md` for contracts and NeuroSafe reuse.
