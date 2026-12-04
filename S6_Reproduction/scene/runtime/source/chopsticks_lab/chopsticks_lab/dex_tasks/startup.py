"""Shared operator-captured task home; explicit startup files take priority."""
from pathlib import Path
from .catalog import TASK_IDS


def resolve_startup_config(root, task_id=None, override=None):
    root = Path(root)
    if override is not None:
        return Path(override)
    if task_id in TASK_IDS:
        return root / "configs/scenes/dex_tasks/home/operator_baseline.json"
    return root / "configs/teleop/dual_tracker_gloves.json"
