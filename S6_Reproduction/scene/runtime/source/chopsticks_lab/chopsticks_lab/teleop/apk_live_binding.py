"""Explicit startup selection of the currently selected right-wrist Tracker.

The receive command's opt-in is the operator assertion. The packet does not
confirm itself: all existing strict adapter checks still apply, and no flags in
the packet are rewritten. A successful probe must be pinned once by the caller;
this module never reconnects, rebinds, arms, or sends a network command.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

from .apk_adapter import ApkAdapter, ApkAdaptResult, MAX_DATAGRAM_BYTES, RECEIVER_APP_VERSIONS
from .apk_binding import BINDING_SCHEMA, MAX_BINDING_BYTES, ReceiverRoleBinding


@dataclass(frozen=True)
class LiveBindingProbe:
    binding: ReceiverRoleBinding | None
    adapter: ApkAdapter | None
    decision: ApkAdaptResult


def probe_selected_tracker_binding(vendor, raw: bytes, received_monotonic_s: float,
                                   *, source_ip: str, expected_source_ip: str) -> LiveBindingProbe:
    """Pure one-frame probe; never returns a usable adapter until fully eligible.

    The first frame cannot prove hardware identity or absolute one-way age.
    Thereafter the caller retains this exact adapter and its freshness, sequence
    and latched binding-revocation state. A rejected probe never emits a Tracker.
    """
    def reject(reason):
        return LiveBindingProbe(None, None, ApkAdaptResult(False, False, reason, invalidate=True))

    if source_ip != expected_source_ip:
        return reject("live_binding_source_ip_mismatch")
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_DATAGRAM_BYTES:
        return reject("live_binding_invalid_datagram_size")
    try:
        packet = vendor.parse_json(raw.decode("utf-8"))
        vendor.validate_packet(packet)
        if packet.get("app_version") not in RECEIVER_APP_VERSIONS:
            return reject("live_binding_requires_reviewed_receiver_app_version")
        fields = ("session_id", "space_epoch", "tracker_index", "source_device_id",
                  "reported_serial", "identity_mapping_id", "unity_origin_mode", "native_reference_type")
        binding = ReceiverRoleBinding(schema=BINDING_SCHEMA, operator_confirmed=True,
            source_ip=source_ip, **{field: packet[field] for field in fields})
    except (KeyError, TypeError, ValueError, UnicodeError, RecursionError):
        return reject("live_binding_invalid_candidate")
    # The candidate only supplies the explicit receiver-side role assertion.
    # Existing version/role/identity honesty, pose, timing, focus and presence
    # checks decide eligibility. In particular a legacy 0.3.3 packet cannot use
    # this path, and an unavailable-device placeholder cannot form a binding.
    adapter = ApkAdapter(vendor, role_binding=binding)
    decision = adapter.adapt(raw, received_monotonic_s, source_ip=source_ip)
    if not decision.eligible or decision.packet is None or decision.invalidate:
        return LiveBindingProbe(None, None, decision)
    return LiveBindingProbe(binding, adapter, decision)


def write_live_binding(binding: ReceiverRoleBinding, output_path: Path) -> None:
    """Save one exact binding audit before forwarding; private, new file only."""
    if not isinstance(binding, ReceiverRoleBinding):
        raise ValueError("live binding must be a validated ReceiverRoleBinding")
    raw = (json.dumps(asdict(binding), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    if len(raw) > MAX_BINDING_BYTES:
        raise ValueError("live binding exceeds bounded document size")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(Path(output_path), flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(descriptor)
    finally:
        os.close(descriptor)
