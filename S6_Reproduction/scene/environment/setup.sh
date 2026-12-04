#!/usr/bin/env bash
set -euo pipefail
bundle_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CONDA_PREFIX:?Activate a Python 3.11 Conda environment first}"
: "${ISAACSIM_PATH:?Set the Isaac Sim 5.1.0 installation directory first}"
set +u
source "$ISAACSIM_PATH/setup_conda_env.sh"
set -u
python -m pip install -r "$bundle_root/environment/requirements-scene.txt" --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-deps -e "$bundle_root/vendor/IsaacLab/source/isaaclab"
