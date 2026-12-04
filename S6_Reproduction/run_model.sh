#!/usr/bin/env bash
set -euo pipefail
bundle_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
policy_python="${POLICY_PYTHON:-$bundle_root/model/code/wuji-openpi/.venv/bin/python}"
export OPENPI_STREAM_RESTORE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENPI_OFFLINE=1
export OPENPI_DATA_HOME="$bundle_root/model/cache/openpi"
exec "$policy_python" "$bundle_root/model/ops/serve_pi05.py" \
 --warmup "$bundle_root/model/fixtures/validation20/episode_000005_frame_000000.npz" \
 --output "$bundle_root/runs/model_$(date +%Y%m%d_%H%M%S)_$$" "$@"
