#!/usr/bin/env bash
set -euo pipefail
bundle_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$bundle_root/model/code/wuji-openpi"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
