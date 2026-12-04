"""Strict, transport-independent Sim_TP 1.0.2 / SAT1/2 wire contract.

This module owns no sockets, robot outputs, clock synchronization or replay
watermarks. ``ready`` means packet-local input qualification only. A control
coordinator must additionally qualify fresh arrivals, identities and engagement.
The five wire entries are DEVICE slots; they are never anatomical role indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import struct
from typing import Iterable


MAGIC = b"SAT1"
VERSION = 2
APP_BUILD = 3
APP_VERSION = "1.0.2"
PORT = 9012
SIZE = PACKET_BYTES = 1088
HEADER_BYTES = 128
DEVICE_BYTES = 192
DEVICE_COUNT = 5
HEADER = struct.Struct("<4sHHHHiQd16s16sQIff")
DEVICE = struct.Struct("<8BiiQQ4d7fifdI16s")
ROLE_NAMES = ("left_wrist", "left_upper_arm", "right_wrist", "right_upper_arm")
ROLE_LABELS = ("LW", "LU", "RW", "RU")
ZERO_UUID = "0" * 32
ZERO_POSITION = (0.0, 0.0, 0.0)
IDENTITY_QUATERNION = (0.0, 0.0, 0.0, 1.0)
_ROLE_ALIASES = (
    ("left wrist", "wrist left", "左手腕", "左腕"),
    ("left elbow", "left upper arm", "left upperarm", "左手肘", "左肘", "左上臂"),
    ("right wrist", "wrist right", "右手腕", "右腕"),
    ("right elbow", "right upper arm", "right upperarm", "右手肘", "右肘", "右上臂"),
)


class ProtocolError(ValueError):
    """Malformed, unsupported or self-inconsistent SAT1 datagram."""


@dataclass(frozen=True)
class ProtocolThresholds:
    sender_pose_age_max_s: float = 0.25
    binding_observed_age_max_s: float = 1.5
    wrist_upper_arm_pair_skew_max_s: float = 0.05

    def __post_init__(self):
        for value in vars(self).values():
            if not math.isfinite(value) or value <= 0:
                raise ValueError("SAT1 time thresholds must be finite and positive")


DEFAULT_THRESHOLDS = ProtocolThresholds()


def logical_role(raw: str) -> int:
    """Match the exact Windows 1.0.2 role whitelist; unknown names remain 255."""
    value = raw.strip().lower().replace("_", " ")
    return next((i for i, aliases in enumerate(_ROLE_ALIASES) if value in aliases), 255)


def _role_id(key: int | str) -> int:
    if isinstance(key, int) and not isinstance(key, bool) and 0 <= key < 4:
        return key
    if isinstance(key, str):
        if key in ROLE_NAMES:
            return ROLE_NAMES.index(key)
        if key.upper() in ROLE_LABELS:
            return ROLE_LABELS.index(key.upper())
    raise KeyError(f"Unknown logical Tracker role: {key!r}")


@dataclass(frozen=True)
class SAT1Role:
    """One physical device slot, preserving raw diagnostics and logical grouping."""

    slot_id: int
    present: bool = False
    binding_valid: bool = False
    pose_valid: bool = False
    binding_source: int = 0
    logical_role: int = 255
    system_role: str = ""
    tracker_index: int = -1
    source_device_id: int = -1
    source_observation_seq: int = 0
    complete_pose_seq: int = 0
    app_read_time: float = 0.0
    position_observed_time: float = -1.0
    rotation_observed_time: float = -1.0
    complete_pose_time: float = -1.0
    position_m: tuple[float, float, float] = ZERO_POSITION
    orientation_xyzw: tuple[float, float, float, float] = IDENTITY_QUATERNION
    tracking_state: int = 0
    is_tracked_raw: float = 0.0
    binding_observed_time: float = -1.0
    binding_revision: int = 0
    binding_token: str = ZERO_UUID
    issues: tuple[str, ...] = field(default=(), compare=False)

    @property
    def role_id(self) -> int:
        return self.logical_role

    @property
    def name(self) -> str:
        return ROLE_NAMES[self.logical_role] if self.logical_role < 4 else "other"

    @property
    def label(self) -> str:
        return ROLE_LABELS[self.logical_role] if self.logical_role < 4 else "OTHER"

    @property
    def ready(self) -> bool:
        return bool(self.pose_valid and not self.issues)

    @property
    def identity(self) -> tuple:
        return (self.binding_token, self.binding_revision, self.tracker_index,
                self.source_device_id, self.logical_role, self.system_role)

    def to_dict(self) -> dict:
        """The reference decoder's field names; wire numbers remain unnormalized."""
        result = {k: v for k, v in vars(self).items() if k not in ("logical_role", "issues")}
        result.update(role_id=self.logical_role, role=self.name)
        result["position_m"] = list(self.position_m)
        result["orientation_xyzw"] = list(self.orientation_xyzw)
        return result


@dataclass(frozen=True)
class SAT1Packet:
    app_build: int
    flags: int
    space_epoch: int
    packet_seq: int
    send_monotonic_s: float
    session_uuid: str
    world_uuid: str
    world_calibration_epoch: int
    world_status: int
    requested_hz: float
    local_submit_hz: float
    roles: tuple[SAT1Role, ...]
    thresholds: ProtocolThresholds = field(default=DEFAULT_THRESHOLDS, compare=False, repr=False)

    @property
    def protocol(self) -> str:
        return "SAT1/2"

    @property
    def app_version(self) -> str:
        return APP_VERSION if self.app_build == APP_BUILD else f"build-{self.app_build}"

    @property
    def common_ready(self) -> bool:
        return bool(self.flags == 119 and self.world_status == 4 and
                    self.world_uuid != ZERO_UUID and self.world_calibration_epoch > 0)

    @property
    def common_issues(self) -> tuple[str, ...]:
        """Explain existing header gates; never substitute for common_ready."""
        issues = []
        if not self.flags & 1:
            issues.append('SENDER_OFF')
        if (not self.flags & 2 or self.world_status != 4 or
                self.world_uuid == ZERO_UUID or self.world_calibration_epoch <= 0):
            issues.append('WORLD_NOT_READY')
        if not self.flags & 4:
            issues.append('APP_UNFOCUSED')
        if self.flags & 8:
            issues.append('APP_PAUSED')
        if not self.flags & 16:
            issues.append('USER_PRESENCE_MISSING')
        if not self.flags & 32:
            issues.append('XR_NOT_RUNNING')
        if not self.flags & 64:
            issues.append('XR_UNFOCUSED')
        return tuple(issues)

    def roles_for(self, key: int | str) -> tuple[SAT1Role, ...]:
        logical = _role_id(key)
        # An assigned but stale duplicate also blocks arbitrary device selection.
        return tuple(r for r in self.roles if r.binding_source and r.logical_role == logical)

    def role(self, key: int | str) -> SAT1Role | None:
        candidates = self.roles_for(key)
        return candidates[0] if len(candidates) == 1 else None

    def side_ready(self, side: str) -> bool:
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        first = 0 if side == "left" else 2
        wrist, upper = self.role(first), self.role(first + 1)
        return bool(self.common_ready and wrist and upper and wrist.ready and upper.ready and
                    abs(wrist.complete_pose_time - upper.complete_pose_time) <=
                    self.thresholds.wrist_upper_arm_pair_skew_max_s + 1e-9)

    def to_dict(self) -> dict:
        result = {k: v for k, v in vars(self).items() if k not in ("roles", "thresholds")}
        result.update(protocol=self.protocol, app_version=self.app_version,
                      common_ready=self.common_ready, roles=[r.to_dict() for r in self.roles])
        return result


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ProtocolError(reason)


def _fresh(observed: float, sent: float, maximum: float) -> bool:
    return 0 <= observed <= sent and sent - observed <= maximum + 1e-9


def decode_packet(data: bytes, *, thresholds: ProtocolThresholds = DEFAULT_THRESHOLDS,
                  expected_app_build: int = APP_BUILD) -> SAT1Packet:
    """Decode and validate one datagram, with no receiver-side state mutation.

    Duplicate anatomical role assignments are legal diagnostics and disable those
    roles' ``ready``. Duplicate physical identities and malformed claims reject
    the whole datagram, matching the Windows SAT1/2 reference contract.
    """
    _require(isinstance(data, (bytes, bytearray, memoryview)) and len(data) == SIZE, "size")
    values = HEADER.unpack_from(data)
    magic, version, size, build, flags, space, seq, sent, session, world, epoch, status, hz, submit = values
    _require((magic, version, size, build) == (MAGIC, VERSION, SIZE, expected_app_build), "protocol/build")
    _require(flags & ~127 == 0 and space >= 0 and seq > 0, "flags/epoch/sequence")
    _require(all(math.isfinite(v) and v >= 0 for v in (sent, hz, submit)), "header numeric")
    _require(hz == 60 and status <= 6 and session != bytes(16), "header identity/status")
    _require(bytes(data[84:128]) == bytes(44), "header reserved")
    if flags & 2:
        _require(status == 4 and epoch > 0 and world != bytes(16), "valid world inconsistency")
    common_ready = flags == 119 and status == 4 and world != bytes(16) and epoch > 0
    roles = []
    identities = [set(), set(), set()]
    for slot in range(DEVICE_COUNT):
        offset = HEADER_BYTES + slot * DEVICE_BYTES
        fields = DEVICE.unpack_from(data, offset)
        rid, present, bound, valid, source, logical, name_len, reserved, index, device, observation, complete = fields[:12]
        read, pos_t, rot_t, complete_t = fields[12:16]
        position, quaternion = tuple(fields[16:19]), tuple(fields[19:23])
        tracking, is_tracked, binding_t, revision, token = fields[23:]
        _require(rid == slot and all(v in (0, 1) for v in (present, bound, valid)) and source in (0, 1), "device flags")
        _require(reserved == 0 and name_len <= 63 and logical in (0, 1, 2, 3, 255), "device fields")
        name_field = bytes(data[offset + 128:offset + 192])
        _require(name_field[name_len:] == bytes(64 - name_len), "role name padding")
        try:
            raw = name_field[:name_len].decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ProtocolError("role name UTF8") from exc
        _require("\x00" not in raw and logical == logical_role(raw), "raw/logical role")
        _require(-1 <= index <= 4 and device >= -1, "device range")
        _require(all(math.isfinite(v) for v in (read, pos_t, rot_t, complete_t, *position,
                                               *quaternion, is_tracked, binding_t)), "nonfinite device")
        _require(0 <= read <= sent and all(t == -1 or 0 <= t <= read for t in (pos_t, rot_t, complete_t)), "device time")
        _require(binding_t == -1 or 0 <= binding_t <= sent, "binding time")
        if source == 0:
            _require(logical == 255 and name_len == 0 and not (present or bound or valid) and
                     (index, device, observation, complete, revision) == (-1, -1, 0, 0, 0), "missing identity")
            _require((pos_t, rot_t, complete_t, binding_t) == (-1, -1, -1, -1) and token == bytes(16), "missing times/token")
            _require(position == ZERO_POSITION and quaternion == IDENTITY_QUATERNION and tracking == 0 and is_tracked == 0, "missing pose")
        else:
            _require(name_len > 0 and index == slot and device >= 0 and revision > 0 and token != bytes(16), "bound identity")
            if bound:
                _require(_fresh(binding_t, sent, thresholds.binding_observed_age_max_s), "binding stale")
                for seen, identity in zip(identities, (index, device, token)):
                    _require(identity not in seen, "duplicate binding")
                    seen.add(identity)
        if valid:
            _require(common_ready and present and bound and source == 1, "valid without context")
            _require(observation > 0 and complete > 0 and tracking & 3 == 3 and is_tracked > 0.5, "tracking")
            _require(0.99 <= sum(v * v for v in quaternion) <= 1.01, "quaternion norm")
            _require(max(pos_t, rot_t) <= complete_t <= read, "incomplete observation")
            _require(all(_fresh(t, sent, thresholds.sender_pose_age_max_s) for t in (pos_t, rot_t, complete_t)), "stale valid pose")
        else:
            # The v2 writer canonicalizes invalid pose payloads; identities and
            # observation diagnostics remain available but cannot leak a target.
            _require(position == ZERO_POSITION and quaternion == IDENTITY_QUATERNION, "invalid pose payload")
        roles.append(SAT1Role(slot, bool(present), bool(bound), bool(valid), source, logical, raw,
                              index, device, observation, complete, read, pos_t, rot_t, complete_t,
                              position, quaternion, tracking, is_tracked, binding_t, revision, token.hex()))
    for logical in range(4):
        conflicting = [r.slot_id for r in roles if r.binding_source and r.logical_role == logical]
        if len(conflicting) > 1:
            for slot in conflicting:
                roles[slot] = replace(roles[slot], issues=("duplicate_logical_role",))
    return SAT1Packet(build, flags, space, seq, sent, session.hex(), world.hex(), epoch, status,
                      hz, submit, tuple(roles), thresholds)


def _uuid_bytes(value: str) -> bytes:
    _require(isinstance(value, str) and len(value) == 32, "UUID hex length")
    try:
        result = bytes.fromhex(value)
    except ValueError as exc:
        raise ProtocolError("UUID hex") from exc
    _require(len(result) == 16, "UUID hex bytes")
    return result


def encode_packet(packet: SAT1Packet, *, validate: bool = True) -> bytes:
    """Reference encoder for synthetic tests and cross-language comparison only."""
    _require(len(packet.roles) == DEVICE_COUNT, "device count")
    data = bytearray(SIZE)
    try:
        HEADER.pack_into(data, 0, MAGIC, VERSION, SIZE, packet.app_build, packet.flags,
                         packet.space_epoch, packet.packet_seq, packet.send_monotonic_s,
                         _uuid_bytes(packet.session_uuid), _uuid_bytes(packet.world_uuid),
                         packet.world_calibration_epoch, packet.world_status,
                         packet.requested_hz, packet.local_submit_hz)
        for slot, r in enumerate(packet.roles):
            name = r.system_role.encode("utf-8", errors="strict")
            _require(len(name) <= 63 and "\x00" not in r.system_role, "role name length/NUL")
            _require(len(r.position_m) == 3 and len(r.orientation_xyzw) == 4, "pose shape")
            offset = HEADER_BYTES + slot * DEVICE_BYTES
            DEVICE.pack_into(data, offset, r.slot_id, int(r.present), int(r.binding_valid), int(r.pose_valid),
                             r.binding_source, r.logical_role, len(name), 0, r.tracker_index, r.source_device_id,
                             r.source_observation_seq, r.complete_pose_seq, r.app_read_time,
                             r.position_observed_time, r.rotation_observed_time, r.complete_pose_time,
                             *r.position_m, *r.orientation_xyzw, r.tracking_state, r.is_tracked_raw,
                             r.binding_observed_time, r.binding_revision, _uuid_bytes(r.binding_token))
            data[offset + 128:offset + 128 + len(name)] = name
    except (struct.error, OverflowError, UnicodeEncodeError) as exc:
        raise ProtocolError("cannot encode SAT1 fields") from exc
    encoded = bytes(data)
    if validate:
        decode_packet(encoded, thresholds=packet.thresholds)
    return encoded


def make_synthetic_packet(profile: str = "right", *, packet_seq: int = 1,
                          send_time: float = 10.0, observation_seq: int | None = None,
                          session_uuid: str = "00112233445566778899aabbccddeeff",
                          world_uuid: str = "102132435465768798a9bacbdcedfe0f",
                          system_roles: Iterable[str] | None = None) -> SAT1Packet:
    """Clearly synthetic DEVICE-slot fixture; never opens a network connection.

    ``system_roles`` permits swapped/unknown/duplicate-role fixtures without
    confusing physical slot order with body grouping.
    """
    choices = {"right": ("Right Wrist", "Right Elbow"),
               "left": ("Left Wrist", "Left Elbow"),
               "bilateral": ("Left Wrist", "Left Elbow", "Right Wrist", "Right Elbow"),
               "missing": ()}
    if system_roles is None:
        if profile not in choices:
            raise ValueError("unknown synthetic profile")
        names = choices[profile]
    else:
        names = tuple(system_roles)
    if len(names) > DEVICE_COUNT:
        raise ValueError("at most five synthetic devices")
    seq = packet_seq if observation_seq is None else observation_seq
    devices = []
    for slot in range(DEVICE_COUNT):
        if slot >= len(names):
            devices.append(SAT1Role(slot, app_read_time=send_time))
            continue
        devices.append(SAT1Role(slot_id=slot, present=True, binding_valid=True, pose_valid=True,
                               binding_source=1, logical_role=logical_role(names[slot]), system_role=names[slot],
                               tracker_index=slot, source_device_id=100 + slot,
                               source_observation_seq=seq, complete_pose_seq=seq,
                               app_read_time=send_time, position_observed_time=send_time,
                               rotation_observed_time=send_time, complete_pose_time=send_time,
                               position_m=(0.1 * slot, -0.2 * slot, 0.3), tracking_state=3,
                               is_tracked_raw=1.0, binding_observed_time=send_time,
                               binding_revision=1, binding_token=f"{slot + 1:032x}"))
    packet = SAT1Packet(APP_BUILD, 119, 0, packet_seq, send_time, session_uuid, world_uuid,
                        1, 4, 60.0, 60.0, tuple(devices))
    # Apply the same conflict annotation and validation as real wire input.
    return decode_packet(encode_packet(packet))
