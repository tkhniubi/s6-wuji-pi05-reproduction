"""Local, explicit right-wrist assignment for reviewed APK 0.3.5/0.3.6 streams.

This is an operator assertion for one runtime session, NOT authentication,
permanent tracker identity, a coordinate calibration, or permission to arm.
No sockets, SDKs, discovery, auto-confirmation, or writes are performed here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import stat


BINDING_SCHEMA = "chopsticks.apk_receiver_role_binding.v1"
MAX_BINDING_BYTES = 16384
MAX_STRING_LENGTH = 512
MAX_SAFE_INTEGER = 2**53 - 1


def _string(value, field, *, empty=False):
    if (not isinstance(value, str) or len(value) > MAX_STRING_LENGTH or
            (not empty and not value.strip()) or
            any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError(f"{field}: expected bounded printable string")


def _integer(value, field, *, maximum=MAX_SAFE_INTEGER):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{field}: expected integer in 0..{maximum}")


@dataclass(frozen=True, slots=True)
class ReceiverRoleBinding:
    """Exact session-scoped binding, confirmed by an operator at the receiver.

    ``reported_serial`` is compared even when empty. It is only a runtime
    reported value and is not claimed to be a manufacturer's permanent serial.
    A changed identity/session/space requires a newly reviewed binding and a
    restarted adapter; loading this object never arms the downstream mapper.
    """

    schema: str
    operator_confirmed: bool
    source_ip: str
    session_id: str
    space_epoch: int
    tracker_index: int
    source_device_id: int
    reported_serial: str
    identity_mapping_id: str
    unity_origin_mode: str
    native_reference_type: str

    def __post_init__(self):
        if self.schema != BINDING_SCHEMA:
            raise ValueError("unsupported receiver role binding schema")
        if self.operator_confirmed is not True:
            raise ValueError("local operator confirmation is required")
        for field in ("source_ip", "session_id", "identity_mapping_id",
                      "unity_origin_mode", "native_reference_type"):
            _string(getattr(self, field), field)
        _string(self.reported_serial, "reported_serial", empty=True)
        try:
            ip = ipaddress.IPv4Address(self.source_ip)
        except ipaddress.AddressValueError as exc:
            raise ValueError("source_ip must be an exact numeric IPv4 address") from exc
        if (str(ip) != self.source_ip or ip.is_multicast or ip.is_unspecified or
                int(ip) >> 24 == 0 or int(ip) >> 24 >= 224):
            raise ValueError("source_ip must be a unicast IPv4 address")
        for field in ("space_epoch", "source_device_id"):
            _integer(getattr(self, field), field)
        _integer(self.tracker_index, "tracker_index", maximum=4)

    @property
    def sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def metadata(self) -> dict:
        """Aggregate provenance only: never leak the bound IP or runtime IDs."""
        return {"configured": True, "schema": self.schema, "sha256": self.sha256,
                "operator_confirmed": True, "authenticated": False}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate binding JSON key")
        result[key] = value
    return result


def _no_constant(value):
    raise ValueError("nonfinite binding JSON number")


def read_role_binding_document(path: Path) -> tuple[dict, str]:
    """Read exact-schema JSON and its byte hash; does not confirm a binding.

    On platforms providing O_NOFOLLOW/O_NONBLOCK, the descriptor open also
    prevents a leaf symlink race or a FIFO race from bypassing the precheck.
    This is bounded local input handling, not a filesystem security sandbox.
    Callers must validate field values with ``ReceiverRoleBinding`` before use.
    """
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BINDING_BYTES:
        raise ValueError("receiver role binding must be a bounded regular non-symlink file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_size > MAX_BINDING_BYTES:
            raise ValueError("receiver role binding opened file is not bounded and regular")
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            raise ValueError("receiver role binding changed during opening")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read(MAX_BINDING_BYTES + 1)
    finally:
        os.close(descriptor)
    if not 0 < len(raw) <= MAX_BINDING_BYTES:
        raise ValueError("receiver role binding size is empty or exceeds limit")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=_no_constant)
    except (UnicodeDecodeError, RecursionError, ValueError) as exc:
        raise ValueError("invalid receiver role binding JSON") from exc
    if not isinstance(value, dict) or set(value) != {field.name for field in fields(ReceiverRoleBinding)}:
        raise ValueError("receiver role binding fields must match the complete schema")
    return value, hashlib.sha256(raw).hexdigest()


def load_role_binding(path: Path) -> ReceiverRoleBinding:
    """Load only an already confirmed, strictly validated local role binding."""
    value, _ = read_role_binding_document(path)
    return ReceiverRoleBinding(**value)
