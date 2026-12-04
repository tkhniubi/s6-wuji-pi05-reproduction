#!/usr/bin/env bash
set -euo pipefail
bundle_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sim_install="${ISAACSIM_PATH:-}"
if [[ -z "$sim_install" && -n "${ISAACLAB_PATH:-}" && -d "$ISAACLAB_PATH/_isaac_sim" ]]; then
 sim_install="$(readlink -f "$ISAACLAB_PATH/_isaac_sim")"
fi
if [[ ! -f "$sim_install/python.sh" ]]; then
 echo 'Set ISAACSIM_PATH to your Isaac Sim 5.1.0 directory (or ISAACLAB_PATH to your existing installation).' >&2
 exit 2
fi
export TERM=xterm PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=232
export ISAACLAB_PATH="$bundle_root/vendor/IsaacLab"
if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
 set +u
 source "$sim_install/setup_conda_env.sh"
 set -u
 # Match the existing tested Conda C++ runtime before Kit loads system ICU dependencies.
 if [[ -r "$CONDA_PREFIX/lib/libstdc++.so.6" ]]; then
  export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
 fi
 sim_python="$CONDA_PREFIX/bin/python"
else
 sim_python="$sim_install/python.sh"
fi
export PYTHONPATH="$bundle_root/vendor/IsaacLab/source/isaaclab:$bundle_root/runtime/source/chopsticks_lab:${PYTHONPATH:-}"
exec "$sim_python" "$bundle_root/scripts/scene.py" "$@"
