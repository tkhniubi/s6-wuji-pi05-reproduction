"""Integrity-pinned Hand Capture 0.2.3 decoder and optional pure SDK algorithm.

Importing this module or loading the decoder never initializes a Wuji session.
The frozen delivery stays byte-identical; this adapter owns stricter checks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

from .apk_vendor import PROJECT_ROOT, _module

DELIVERY_ROOT = PROJECT_ROOT / "vendor/vivewuji/deliverables/focusvision-handcapture/0.2.3"
MANIFEST_SHA256 = "1529432d64326b443b8396aeca103175c5aed08e56b5063d1fc9c35de23d3206"
SOURCE_SHA256 = "2c5cf994f780245d3d43287705f1e48bd5fb284af0100b042af460883cf13a9e"
SUPPORTED_APP_VERSIONS = frozenset(("0.1.0", "0.1.1", "0.2.0", "0.2.1", "0.2.2", "0.2.3"))
HAND_ONLY_VERSIONS = frozenset(("0.2.2", "0.2.3"))


def verify_vendor(root=DELIVERY_ROOT):
    root = Path(root).resolve()
    raw = (root / "MANIFEST.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Hand Capture 0.2.3 manifest hash mismatch")
    manifest = json.loads(raw)
    for entry in manifest["files"]:
        relative = PurePosixPath(entry["path"])
        path = root.joinpath(*relative.parts)
        if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(root):
            raise ValueError("Hand Capture delivery path escapes root")
        data = path.read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Hand Capture frozen file changed: {relative}")
    return {"version": "0.2.3", "files_verified": len(manifest["files"]),
            "manifest_sha256": MANIFEST_SHA256, "source_sha256": SOURCE_SHA256}


def load_vendor(root=DELIVERY_ROOT):
    verify_vendor(root)
    module = _module(Path(root) / "handcapture.py", "handcapture_023", SOURCE_SHA256)
    if module.SUPPORTED_APP_VERSIONS != SUPPORTED_APP_VERSIONS:
        raise ValueError("Hand Capture explicit version allowlist differs")
    return module


def create_sdk_backend():
    """Explicit algorithm only: WujiHand2/Right. No device APIs are used."""
    return load_vendor().SDKBackend()
