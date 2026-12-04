"""Strict, versioned *internal* simulation input protocol.

This is not the existing Android APK wire format. An explicit, reviewed adapter
is required. Human skeleton angles must never be labelled as robot joint angles.
All timestamps are monotonic seconds within one sender session, not wall time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any

SCHEMA = "chopsticks.sim_input.v1"
MAX_PACKET_BYTES = 16384
SUPPORTED_FRAMES = frozenset({"unity_lh_yup", "sim_world_rh_zup", "openxr_rh_xright_yup_zback"})
WUJI_JOINT_NAMES = (
    "r_thumb_cmc_flex", "r_thumb_cmc_abd", "r_thumb_mcp", "r_thumb_ip",
    *(f"r_{finger}_{joint}" for finger in
      ("index_finger", "middle_finger", "ring_finger", "pinky")
      for joint in ("mcp_flex", "mcp_abd", "pip", "dip")),
)


class PacketError(ValueError):
    """Malformed, ambiguous, unsupported or unsafe input."""


def finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PacketError(f"{label} must be a real number, not bool")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise PacketError(f"{label} is not finite") from exc
    if not math.isfinite(result):
        raise PacketError(f"{label} is not finite")
    return result


def vector(value: Any, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise PacketError(f"{label} must contain {length} values")
    return tuple(finite_number(item, label) for item in value)


def unit_quaternion(value: Any) -> tuple[float, float, float, float]:
    values = vector(value, 4, "quaternion_xyzw")
    norm = math.sqrt(sum(item * item for item in values))
    if not math.isfinite(norm) or abs(norm - 1.0) > 0.001:
        raise PacketError("quaternion_xyzw must have unit norm within 0.001")
    return tuple(item / norm for item in values)


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 128:
        raise PacketError(f"{label} must be a nonempty string of at most 128 characters")
    if any(ord(char) < 32 for char in value):
        raise PacketError(f"{label} contains control characters")
    return value


def _integer(value: Any, label: str) -> int:
    if type(value) is not int or not 0 <= value <= (2**53 - 1):
        raise PacketError(f"{label} must be an integer in [0, 2**53-1]")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise PacketError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise PacketError(f"non-finite JSON constant: {value}")


@dataclass(frozen=True)
class Packet:
    schema: str
    kind: str
    side: str
    source: str
    session_id: str
    space_epoch: int
    seq: int
    source_time_s: float
    tracking_valid: bool
    metadata: dict = field(default_factory=dict, kw_only=True)

    @property
    def identity(self) -> tuple[str, str, int]:
        return self.source, self.session_id, self.space_epoch


@dataclass(frozen=True)
class TrackerPacket(Packet):
    frame: str
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]


@dataclass(frozen=True)
class HandPacket(Packet):
    joint_names: tuple[str, ...]
    joint_positions_rad: tuple[float, ...]


@dataclass(frozen=True)
class ControlPacket(Packet):
    action: str


_COMMON = set(Packet.__dataclass_fields__) - {"metadata"}


def _metadata(raw: Any) -> dict:
    allowed = {"joint_order_status", "source_timestamp_us", "source_frame_id", "confidence",
               "source_clock", "replay", "adapter_version", "apk_role_assignment_mode",
               "apk_role_source", "apk_identity_verified", "apk_operator_role_confirmed",
               "receiver_role_binding_sha256", "receiver_operator_confirmed", "handcapture"}
    if not isinstance(raw, dict) or not set(raw) <= allowed:
        raise PacketError("metadata must use documented advisory fields only")
    for key, value in raw.items():
        if key == "handcapture":
            _handcapture_metadata(value)
        elif key == "confidence":
            values = vector(value, 21, "confidence")
            if any(not 0 <= item <= 1 for item in values):
                raise PacketError("confidence must be in [0,1]")
        elif key in ("replay", "apk_identity_verified", "apk_operator_role_confirmed",
                     "receiver_operator_confirmed"):
            if type(value) is not bool:
                raise PacketError(f"{key} must be bool")
        elif key == "receiver_role_binding_sha256":
            # Advisory provenance only. This hash is not a signature or an arm command.
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise PacketError("receiver_role_binding_sha256 must be lowercase SHA256 hex")
        elif key == "source_timestamp_us":
            _integer(value, key)
        else:
            _identifier(value, key)
    return dict(raw)


def _handcapture_metadata(value):
    """Advisory source evidence; never grants tracking validity or local clutch."""
    fields = {"arm_source", "mode", "reason", "query_xr_time", "app_read_time",
              "send_time", "xr_anchor_age", "receiver_monotonic_time",
              "tracker_index", "joint_flags", "tracker_flags", "hand_result",
              "tracker_result", "context_flags", "arm_pose_valid", "finger_valid"}
    if not isinstance(value, dict) or set(value) != fields:
        raise PacketError("handcapture metadata requires documented source fields")
    for key in ("arm_source", "mode", "reason"):
        _identifier(value[key], key)
    for key in ("arm_pose_valid", "finger_valid"):
        if type(value[key]) is not bool:
            raise PacketError(f"{key} must be bool")
    for key in ("query_xr_time", "tracker_index", "tracker_flags", "hand_result", "tracker_result", "context_flags"):
        if type(value[key]) is not int or not -(2**63) <= value[key] < 2**63:
            raise PacketError(f"{key} must be int64")
    for key in ("app_read_time", "send_time", "xr_anchor_age", "receiver_monotonic_time"):
        finite_number(value[key], key)
    if not isinstance(value["joint_flags"], list) or len(value["joint_flags"]) != 26 or any(
            type(flags) is not int or not 0 <= flags <= 15 for flags in value["joint_flags"]):
        raise PacketError("joint_flags must retain 26 raw OpenXR flag masks")


def parse_packet(raw: bytes | str | dict) -> TrackerPacket | HandPacket | ControlPacket:
    """Parse bounded JSON, rejecting extra fields and nonstandard JSON values."""
    if isinstance(raw, (bytes, str)):
        try:
            encoded = raw if isinstance(raw, bytes) else raw.encode("utf-8")
            if len(encoded) > MAX_PACKET_BYTES:
                raise PacketError("packet exceeds maximum size")
            data = json.loads(encoded.decode("utf-8"), object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise PacketError("invalid JSON packet") from exc
    elif isinstance(raw, dict):
        data = raw
    else:
        raise PacketError("packet must be an object or encoded JSON")
    if not isinstance(data, dict):
        raise PacketError("packet JSON must be an object")
    kind = data.get("kind")
    extra = {"tracker": {"frame", "position_m", "quaternion_xyzw"},
             "hand": {"joint_names", "joint_positions_rad"},
             "control": {"action"}}
    if not isinstance(kind, str) or kind not in extra:
        raise PacketError("unsupported kind")
    actual_keys = set(data) - {"metadata"}
    if actual_keys != _COMMON | extra[kind]:
        raise PacketError(f"{kind} keys differ: missing={(_COMMON | extra[kind]) - set(data)}, "
                          f"extra={set(data) - (_COMMON | extra[kind])}")
    if data["schema"] != SCHEMA or data["side"] != "right":
        raise PacketError("unsupported schema or side; only right simulation inputs supported")
    if type(data["tracking_valid"]) is not bool:
        raise PacketError("tracking_valid must be boolean")
    common = dict(schema=SCHEMA, kind=kind, side="right",
                  source=_identifier(data["source"], "source"),
                  session_id=_identifier(data["session_id"], "session_id"),
                  space_epoch=_integer(data["space_epoch"], "space_epoch"),
                  seq=_integer(data["seq"], "seq"),
                  source_time_s=finite_number(data["source_time_s"], "source_time_s"),
                  tracking_valid=data["tracking_valid"], metadata=_metadata(data.get("metadata", {})))
    if common["source_time_s"] < 0:
        raise PacketError("source_time_s must be nonnegative")
    if kind == "tracker":
        if not isinstance(data["frame"], str) or data["frame"] not in SUPPORTED_FRAMES:
            raise PacketError("unknown coordinate frame")
        position = vector(data["position_m"], 3, "position_m")
        if any(abs(value) > 10000 for value in position):
            raise PacketError("tracker position exceeds 10 km protocol sanity bound")
        return TrackerPacket(**common, frame=data["frame"],
                             position_m=position,
                             quaternion_xyzw=unit_quaternion(data["quaternion_xyzw"]))
    if kind == "hand":
        names = data["joint_names"]
        if not isinstance(names, (list, tuple)) or len(names) != 20:
            raise PacketError("hand requires exactly 20 named robot joints")
        names = tuple(_identifier(name, "joint name") for name in names)
        if len(set(names)) != 20 or set(names) != set(WUJI_JOINT_NAMES):
            raise PacketError("joint_names must be the 20 distinct Wuji2 right robot joints")
        positions = vector(data["joint_positions_rad"], 20, "joint_positions_rad")
        if any(abs(value) > 4 * math.pi for value in positions):
            raise PacketError("hand joint angle exceeds protocol sanity bound; actual limits are stricter")
        return HandPacket(**common, joint_names=names, joint_positions_rad=positions)
    if data["action"] not in ("pause", "reset"):
        raise PacketError("remote control allows pause/reset only; arm/reanchor must be local")
    return ControlPacket(**common, action=data["action"])


def packet_to_dict(packet: Packet) -> dict:
    from dataclasses import asdict
    return asdict(packet)
