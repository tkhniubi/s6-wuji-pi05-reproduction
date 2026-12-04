"""Load reviewed, hash-pinned Focus Vision deliveries; no install/network.

The frozen vendor files are never patched. A newer release needs explicit review
and new pins here. This is integrity checking, not remote sender authentication.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import threading
from types import ModuleType

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DELIVERY_ROOT = (PROJECT_ROOT / "vendor/vivewuji/deliverables/focusvision-telemetry/0.3.6")
PREVIOUS_DELIVERY_ROOT = DEFAULT_DELIVERY_ROOT.with_name("0.3.5")
LEGACY_DELIVERY_ROOT = DEFAULT_DELIVERY_ROOT.with_name("0.3.3")
MANIFEST_SHA256 = "86450a72a6db5b2bc3e06bd7c953397263b9ffafc1dcc69f41c75c9078b97a1f"
VERIFY_SHA256 = "bc127196b02911e3131a6169e7904c777b1ceacc1dc7e0820049b2073c51ab18"
# Select pins by the complete manifest bytes, never by an untrusted path name or
# packet app_version. Explicitly loading 0.3.5/0.3.3 remains available for records.
_REVIEWED = {
    MANIFEST_SHA256: {
        "version": "0.3.6", "verifier": VERIFY_SHA256,
        "receiver": "2c9ebc3a068102ee51cbbfeeefef588cfe4d18704a09aca20ef3e6e96a705c3e",
        "capture": "fe4ad20eedf8aefb582622a13c96877d648c6936c285e334d69111def271cde0",
        "release": "58c2b0336181a13f7dae1550950f159e98b4edfbebd26bbee719470dfbafa426",
    },
    "2544556a65fc3d7b3cf2495db451b002b0cb9ed8ba4e52b85e4de0759efbc545": {
        "version": "0.3.5", "verifier": VERIFY_SHA256,
        "receiver": "2c9ebc3a068102ee51cbbfeeefef588cfe4d18704a09aca20ef3e6e96a705c3e",
        "capture": "fe4ad20eedf8aefb582622a13c96877d648c6936c285e334d69111def271cde0",
        "release": "a5681c7ac6ebcc4ce623cac34914ed6b05a96a8cf0a079f8dfc907cf8ae05b9b",
    },
    "575263bd3edeed1a8e0b41ee9c6129e31ae433de11ef63b456d2cac9e371380b": {
        "version": "0.3.3",
        "verifier": "ade710edebf42f4e09adffc52a8847ee437904047689cfd6dd10455de0ed6d3e",
        "receiver": "58038701fe35632d42c21461dbc195bff38a918de977d1f08504a3d322e99da3",
        "capture": "fe4ad20eedf8aefb582622a13c96877d648c6936c285e334d69111def271cde0",
        "release": "03b7ad4cd2f4f1d37c0ec190a9038c047a4787e4fe676a7f6d056e4c1439ea5b",
    },
}
_lock = threading.RLock()


def _reviewed_manifest(root: Path) -> tuple[dict, dict]:
    manifest_bytes = (root / "DELIVERY_MANIFEST.json").read_bytes()
    pins = _REVIEWED.get(hashlib.sha256(manifest_bytes).hexdigest())
    if pins is None:
        raise ValueError("Frozen delivery manifest hash mismatch")
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    if manifest["version"] != pins["version"]:
        raise ValueError("Frozen delivery version mismatch")
    return manifest, pins


def verify_vendor(root: Path = DEFAULT_DELIVERY_ROOT) -> dict:
    root = Path(root).resolve()
    manifest, pins = _reviewed_manifest(root)
    for name, expected in manifest["files"].items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or "\\" in name:
            raise ValueError("Unsafe delivery path")
        path = root.joinpath(*rel.parts)
        if not path.resolve().is_relative_to(root):
            raise ValueError("Delivery path escapes root")
        data = path.read_bytes()
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Frozen delivery file changed: {name}")
    # Independently checks original ZIP members, source references and release.
    release = root.parents[2] / "evidence" / f"apk-{pins['version']}.release.json"
    if hashlib.sha256(release.read_bytes()).hexdigest() != pins["release"]:
        raise ValueError("Frozen release evidence hash mismatch")
    verifier = _module(root / "verify_package.py", "verify_" + pins["version"], pins["verifier"])
    return verifier.verify(root)


def _module(path: Path, label: str, expected_hash: str | None = None) -> ModuleType:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"Hash mismatch before import: {label}")
    name = "_chopsticks_fv_" + label.replace(".", "_") + "_" + digest[:16]
    if name in sys.modules:
        return sys.modules[name]
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module  # dataclasses resolves its defining module.
    try:
        exec(compile(data, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_vendor(root: Path = DEFAULT_DELIVERY_ROOT) -> ModuleType:
    with _lock:
        root = Path(root).resolve()
        verify_vendor(root)
        _, pins = _reviewed_manifest(root)
        return _module(root / "receiver/tools/telemetry_receiver.py",
                       "receiver_" + pins["version"], pins["receiver"])


def load_capture_tools(root: Path = DEFAULT_DELIVERY_ROOT) -> ModuleType:
    """Reuse upstream Audit/limits without permanently shadowing generic imports."""
    with _lock:
        vendor = load_vendor(root)
        _, pins = _reviewed_manifest(Path(root).resolve())
        old = sys.modules.get("telemetry_receiver")
        sys.modules["telemetry_receiver"] = vendor
        try:
            # Capture bytes happen to be identical across releases. Its cached
            # module must still be release-specific: imports bind its decoder.
            return _module(Path(root) / "receiver/tools/capture_tracker_udp.py",
                           "capture_" + pins["version"], pins["capture"])
        finally:
            if old is None:
                sys.modules.pop("telemetry_receiver", None)
            else:
                sys.modules["telemetry_receiver"] = old
