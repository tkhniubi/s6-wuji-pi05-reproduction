"""Extract an UNCONFIRMED local role-binding draft; files only, no live input.

The selected envelope is evidence of what was recorded, not authenticated device
identity or proof of physical wrist mounting. Never writes an enabled binding.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import stat

from .apk_adapter import RECEIVER_APP_VERSIONS
from .apk_binding import BINDING_SCHEMA
from .apk_vendor import load_vendor

MAX_INPUT_BYTES = 128 * 1024 * 1024
MAX_LINES = 30000
MAX_LINE_BYTES = 100000


@contextmanager
def _bounded_capture_stream(path):
    """Own the descriptor even when wrapping it as a stream fails."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_size > MAX_INPUT_BYTES:
            raise ValueError("opened input must be a bounded regular capture")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            yield stream
    finally:
        os.close(descriptor)


def create_binding_draft(input_path: Path, receive_index: int, output_path: Path) -> dict:
    """Select exactly one raw envelope; fail before writing on ambiguity/errors."""
    input_path, output_path = Path(input_path), Path(output_path)
    if type(receive_index) is not int or not 1 <= receive_index <= MAX_LINES:
        raise ValueError("receive-index must be1..30000")
    info = input_path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_INPUT_BYTES:
        raise ValueError("input must be a bounded regular non-symlink raw capture")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError("binding draft output already exists; choose a new file")
    vendor = load_vendor()
    digest = hashlib.sha256()
    selected = None
    total_bytes = 0
    # Recheck the descriptor after open: a pathname may change after lstat.
    # O_NONBLOCK prevents a raced FIFO from hanging, O_NOFOLLOW rejects a raced
    # leaf symlink; fstat rejects any nonregular or oversized opened object.
    with _bounded_capture_stream(input_path) as stream:
        count = 0
        while True:
            line = stream.readline(MAX_LINE_BYTES+1)
            if not line:
                break
            count += 1
            total_bytes += len(line)
            if count > MAX_LINES or total_bytes > MAX_INPUT_BYTES or len(line) > MAX_LINE_BYTES or not line.endswith(b"\n"):
                raise ValueError("raw capture is oversized or has a truncated line")
            digest.update(line)
            row = vendor.parse_json(line.decode("utf-8"))
            if not isinstance(row, dict) or row.get("format") != "focusvision.raw_udp.v1":
                raise ValueError("binding drafts require raw UDP envelopes, not wire JSONL")
            index = row.get("receive_index")
            if type(index) is not int or not 1 <= index <= MAX_LINES:
                raise ValueError("invalid envelope receive_index")
            if index == receive_index:
                if selected is not None:
                    raise ValueError("duplicate selected receive_index")
                selected = row
    if selected is None:
        raise ValueError("selected receive_index not found")
    try:
        payload = base64.b64decode(selected["payload_base64"], validate=True)
        if type(selected.get("byte_length")) is not int or selected["byte_length"] != len(payload) or not 0 < len(payload) <= 60000:
            raise ValueError("selected payload length mismatch/limit")
        ip = selected["source_ip"]
        if not isinstance(ip, str):
            raise ValueError("source_ip must be numeric IPv4 string")
        address = ipaddress.IPv4Address(ip)
        if int(address) >> 24 == 0 or int(address) >> 24 >= 224:
            raise ValueError("source_ip must be unicast IPv4")
        packet = vendor.parse_json(payload.decode("utf-8"))
        vendor.validate_packet(packet)
    except (KeyError, TypeError, UnicodeError) as exc:
        raise ValueError("invalid selected raw envelope") from exc
    expected = {"role_assignment_mode": "receiver_configured",
                "operator_role_confirmation_required": False,
                "role_source": "receiver_configuration_not_headset_confirmation",
                "operator_role_confirmed": False, "identity_verified": False, "intended_role": "right_wrist"}
    if (packet.get("app_version") not in RECEIVER_APP_VERSIONS or
            any(type(packet.get(key)) is not type(value) or packet[key] != value for key, value in expected.items())):
        raise ValueError("selected packet is not the reviewed honest035/036 receiver-configured contract")
    if packet["source_device_id"] < 0 or packet["tracker_index"] < 0:
        raise ValueError("select an actual source observation, not an unavailable placeholder")
    # Basic usability only; producing a draft is NOT full stream/control acceptance.
    if not vendor.PacketGate(timeout=.25).accept(packet, now=0.).pose_eligible:
        raise ValueError("selected packet lacks diagnostic pose eligibility; choose a valid observation")
    fields = ("session_id", "space_epoch", "tracker_index", "source_device_id", "reported_serial",
              "identity_mapping_id", "unity_origin_mode", "native_reference_type")
    for name in ("session_id", "reported_serial", "identity_mapping_id", "unity_origin_mode", "native_reference_type"):
        value = packet[name]
        if (not isinstance(value, str) or len(value) > 512 or
                (name != "reported_serial" and not value.strip()) or
                any(ord(char) < 32 or ord(char) == 127 for char in value)):
            raise ValueError(f"selected packet {name} cannot form a bounded role binding")
    draft = {"schema": BINDING_SCHEMA, "operator_confirmed": False, "source_ip": str(address),
             **{name: packet[name] for name in fields}}
    # Deliberately not an enabled ReceiverRoleBinding. User must inspect physical
    # right-wrist identity and make an explicit local confirmation separately.
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(draft, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return {"status": "UNCONFIRMED_BINDING_DRAFT_WRITTEN", "output": str(output_path),
            "capture_sha256": digest.hexdigest(), "receive_index": receive_index,
            "source_matched_flag_trusted": False, "operator_confirmed": False,
            "hardware_identity_authenticated": False, "network_output": False,
            "next_step": "Inspect actual right-wrist device and session, then explicitly confirm locally; this draft is rejected by --role-binding."}
