"""Explicit, file-only confirmation of an existing unconfirmed binding draft.

This saves an operator's right-wrist assignment, not device authentication,
coordinate calibration, hardware permission, or simulation arm permission.
Never opens sockets, selects a device, edits the source draft, or arms anything.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

from .apk_binding import MAX_BINDING_BYTES, ReceiverRoleBinding, read_role_binding_document


def confirm_binding_draft(input_path: Path, output_path: Path, *, confirm_right_wrist: bool = False) -> dict:
    """Write a new confirmed file only after an explicit operator assertion.

    The caller must inspect the selected device/session before asserting the
    flag. This function cannot verify the physical mounting or authenticate it.
    The input must be a complete, valid draft with confirmation exactly false.
    Output creation is exclusive, including under a race with another writer.
    """
    if confirm_right_wrist is not True:
        raise ValueError("explicit --confirm-right-wrist is required; no binding was written")
    input_path, output_path = Path(input_path), Path(output_path)
    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise ValueError("confirmed output must be a new file distinct from the draft")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError("confirmed binding output already exists; choose a new file")
    value, source_sha256 = read_role_binding_document(input_path)
    if value["operator_confirmed"] is not False:
        raise ValueError("input must be an unconfirmed draft with operator_confirmed exactly false")
    # Reuse the runtime loader's full value checks without relaxing its contract.
    # Only this explicit operation changes the confirmation flag; no raw wire
    # fields, source identifiers, epochs, or frame names are manufactured.
    binding = ReceiverRoleBinding(**{**value, "operator_confirmed": True})
    raw = (json.dumps(asdict(binding), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    if len(raw) > MAX_BINDING_BYTES:
        raise ValueError("formatted confirmed binding exceeds the loader's byte limit")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(output_path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(raw)
    finally:
        os.close(descriptor)
    return {
        "status": "CONFIRMED_RIGHT_WRIST_BINDING_WRITTEN",
        "output": str(output_path),
        "source_draft_sha256": source_sha256,
        "output_file_sha256": hashlib.sha256(raw).hexdigest(),
        "binding": binding.metadata(),
        "operator_confirmed": True,
        "source_draft_unchanged": True,
        "hardware_identity_authenticated": False,
        "network_output": False,
        "automatic_arm": False,
        "hardware_commands_sent": 0,
        "next_step": "Use this session-scoped file with --role-binding for simulation only; manual clutch, freshness, and identity checks still apply.",
    }
