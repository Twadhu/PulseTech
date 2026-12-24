#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
NEUROCORE="$(cd -- "$ROOT/../NeuroCore" && pwd)"
PYTHON="$ROOT/.venv-wsl/bin/python"

python3 -m venv --system-site-packages "$ROOT/.venv-wsl"
"$PYTHON" -m pip install -e "$NEUROCORE"
"$PYTHON" -m pip install -e "$ROOT" --no-deps
"$PYTHON" -m pip install pytest ruff

if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  source /opt/ros/jazzy/setup.bash
  export ROS_DOMAIN_ID=74
  export ROS_LOCALHOST_ONLY=1
  export PYTHONPATH="$ROOT/src:$NEUROCORE/src:$ROOT/.venv-wsl/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
  if command -v colcon >/dev/null; then
    cd "$ROOT/ros2_ws"
    colcon build --symlink-install --packages-select machinepulse_ros
  fi
else
  printf '%s\n' 'ROS 2 Jazzy not found; Python simulation remains available.'
fi
if ! command -v gz >/dev/null; then
  printf '%s\n' 'Gazebo Harmonic not found; Gazebo smoke test is not available.'
fi
printf '%s\n' 'Bootstrap complete. No system packages were installed.'
