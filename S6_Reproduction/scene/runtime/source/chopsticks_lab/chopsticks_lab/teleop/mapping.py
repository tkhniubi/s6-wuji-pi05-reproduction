"""Fail-closed relative pose and named robot-joint mapping; no Isaac imports."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .protocol import (ControlPacket, HandPacket, Packet, PacketError, TrackerPacket,
                       WUJI_JOINT_NAMES, finite_number, unit_quaternion, vector)
from .protocol import packet_to_dict, parse_packet


def quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def quat_inverse(q):
    return -q[0], -q[1], -q[2], q[3]


def quat_rotate(q, v):
    return quat_multiply(quat_multiply(q, (*v, 0.0)), quat_inverse(q))[:3]


def quaternion_angle(a, b):
    return 2.0 * math.acos(min(1.0, abs(sum(x * y for x, y in zip(a, b)))))


def float32_limit_roundoff_budget(bound: float) -> float:
    """Numerical representation budget only, never an expanded physical limit.

    Reviewed SDK float32 radians and imported USD float32 degrees incur rounding
    on opposite sides of a nominal boundary (observed 1 ULP near 1.57 rad).
    Four float32 epsilons cover those conversions, with a hard 1e-6 rad cap.
    Callers must explicitly enable this policy; the default mapper is strict.
    """
    magnitude = max(1.0, abs(finite_number(bound, "joint bound")))
    return min(1.0e-6, 4 * 2.0**-23 * magnitude)


def tracker_pose_in_sim(packet: TrackerPacket):
    """Unity (right, up, forward) -> RH sim (forward, left, up).

    Reflection C has det=-1. Rotations transform as C R C^-1, hence quaternion
    vector component transforms as det(C)*C*v, not the same map as position.
    This convention is not a physical hand-eye calibration.
    """
    if packet.frame == "sim_world_rh_zup":
        return packet.position_m, packet.quaternion_xyzw
    if packet.frame == "openxr_rh_xright_yup_zback":
        # Native RH -> RH is a PROPER rotation, det(C)=+1. No Unity reflection.
        x, y, z = packet.position_m
        qx, qy, qz, qw = packet.quaternion_xyzw
        return (-z, -x, y), (-qz, -qx, qy, qw)
    if packet.frame != "unity_lh_yup":
        raise PacketError("unsupported frame")
    x, y, z = packet.position_m
    qx, qy, qz, qw = packet.quaternion_xyzw
    return (z, -x, y), (-qz, qx, -qy, qw)


@dataclass(frozen=True)
class MappingConfig:
    require_hand: bool = True
    # Keyword-only preserves the positional constructor contract of the
    # existing paired/tracker-only modes. False selects explicit hand-only.
    require_tracker: bool = field(default=True, kw_only=True)
    timeout_s: float = 0.25
    translation_scale: float = 1.0
    max_step_m: float = 0.25
    max_step_angle_rad: float = math.pi / 2
    max_offset_m: float = 1.0
    max_source_lag_s: float = 0.25
    hand_joint_names: tuple[str, ...] = WUJI_JOINT_NAMES
    hand_joint_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    hand_limit_float32_roundoff: bool = field(default=False, kw_only=True)
    track_orientation: bool = field(default=True, kw_only=True)
    # Calibrated proper rotation applied after the stated coordinate convention.
    alignment_quaternion_xyzw: tuple[float, float, float, float] = (0., 0., 0., 1.)
    tracker_to_control_position_m: tuple[float, float, float] = (0., 0., 0.)
    tracker_to_control_quaternion_xyzw: tuple[float, float, float, float] = (0., 0., 0., 1.)

    def __post_init__(self):
        if type(self.require_hand) is not bool:
            raise ValueError("require_hand must be bool")
        if type(self.require_tracker) is not bool:
            raise ValueError("require_tracker must be bool")
        if type(self.hand_limit_float32_roundoff) is not bool:
            raise ValueError("hand_limit_float32_roundoff must be bool")
        if type(self.track_orientation) is not bool:
            raise ValueError("track_orientation must be bool")
        if not self.require_tracker and not self.require_hand:
            raise ValueError("at least one of require_tracker or require_hand must be true")
        for name in ("timeout_s", "translation_scale", "max_step_m", "max_step_angle_rad",
                     "max_offset_m", "max_source_lag_s"):
            if finite_number(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be positive")
        if len(self.hand_joint_names) != 20 or set(self.hand_joint_names) != set(WUJI_JOINT_NAMES):
            raise ValueError("hand_joint_names must list each Wuji2 right joint once")
        if self.hand_joint_limits and set(self.hand_joint_limits) != set(self.hand_joint_names):
            raise ValueError("hand_joint_limits must cover all named joints or be empty")
        for name, bounds in self.hand_joint_limits.items():
            lo, hi = vector(bounds, 2, f"joint limit {name}")
            if lo > hi:
                raise ValueError("joint lower limit exceeds upper limit")
        unit_quaternion(self.alignment_quaternion_xyzw)
        unit_quaternion(self.tracker_to_control_quaternion_xyzw)
        vector(self.tracker_to_control_position_m, 3, "tracker control offset")


@dataclass(frozen=True)
class TeleopSnapshot:
    armed: bool
    reason: str
    target_position_m: tuple[float, float, float] | None
    target_quaternion_xyzw: tuple[float, float, float, float] | None
    hand_joint_names: tuple[str, ...]
    hand_joint_positions_rad: tuple[float, ...] | None


@dataclass
class _Stream:
    packet: Packet
    receipt_s: float
    min_clock_offset_s: float
    # Separate normalized computation cache: raw packet/provenance is untouched.
    hand_values: tuple[float, ...] | None = None


class TeleopMapper:
    """Requires explicit local arm/reanchor after every latched fault.

    Receipt time comes from the runner's monotonic clock. Source clock offsets
    only reveal *growth* in latency: an old initial packet cannot be dated
    absolutely without clock synchronization. Do not call arm automatically
    upon receiving data. Snapshot targets are last valid targets while disarmed.
    Joint limits should come from the loaded simulator articulation; without
    them this pure mapper cannot claim physical joint-limit validation.

    Explicit hand-only mode is require_tracker=False, require_hand=True. The
    EE target remains the pose supplied to the latest local arm/reanchor call;
    Tracker packets never drive it or establish a reference in this mode. A
    syntactically valid disabled Tracker stream is ignored (even if tracking
    is invalid), while malformed protocol and regressed receive clocks still
    freeze the group. Hand freshness/faults and control pause/reset are unchanged.
    Runners must also skip arm IK/arm target updates when selecting hand-only.
    """

    def __init__(self, config: MappingConfig | None = None):
        self.config = config or MappingConfig()
        self.armed = False
        self.reason = "initial_disarmed"
        self._streams: dict[str, _Stream] = {}
        # Rejected input must not leave a previously fresh packet usable for
        # local recovery. Keep streams for ordering/clock checks; never clear
        # them as a shortcut that would make an old packet look like a first.
        self._recovery_required: dict[str, str] = {}
        self._last_now_s = None
        self._anchor_tracker = None
        self._anchor_ee = None
        self._target_position = None
        self._target_quaternion = None
        self._hand_target = None

    def _clock(self, now_s: float) -> bool:
        now_s = finite_number(now_s, "now_s")
        if now_s < 0 or (self._last_now_s is not None and now_s < self._last_now_s):
            self._reject_input("receiver_clock_regressed")
            return False
        self._last_now_s = now_s
        return True

    def disarm(self, reason: str = "local_pause") -> None:
        self.armed = False
        self.reason = reason

    def invalidate_input(self, reason: str, kind: str | None = None) -> None:
        """Notify a transport-level rejection that could not reach ingest.

        Use ``kind=None`` when JSON/schema validation did not establish the
        input kind. Unknown or disabled kinds invalidate all required streams.
        This never clears sequence/clock history, sends data, or arms control.
        Recovery requires newer valid input plus an explicit local arm action.
        """
        if not isinstance(reason, str) or not reason or len(reason) > 128 or any(
                ord(character) < 32 for character in reason):
            raise ValueError("input invalidation reason must be bounded nonempty text")
        self._reject_input(reason, kind)

    def _reject_input(self, reason: str, kind: str | None = None) -> None:
        """Latch recovery until a newer valid sample of each affected input.

        Unknown/malformed input cannot be attributed safely, so it invalidates
        all selected streams. A disabled stream's malformed data likewise
        cannot be used to recover from the group-wide protocol fault.
        """
        required = (("tracker",) if self.config.require_tracker else ()) + (
            ("hand",) if self.config.require_hand else ())
        for selected in ((kind,) if kind in required else required):
            self._recovery_required[selected] = reason
        self.disarm(reason)

    def reset(self) -> None:
        self.disarm("local_reset")
        self._streams.clear()
        self._recovery_required.clear()
        self._anchor_tracker = self._anchor_ee = None
        # Preserve last target to avoid a reset jumping the simulated robot.

    def _pose(self, packet: TrackerPacket):
        position, rotation = tracker_pose_in_sim(packet)
        offset = quat_rotate(rotation, self.config.tracker_to_control_position_m)
        position = tuple(a + b for a, b in zip(position, offset))
        rotation = quat_multiply(rotation, self.config.tracker_to_control_quaternion_xyzw)
        alignment = self.config.alignment_quaternion_xyzw
        return quat_rotate(alignment, position), quat_multiply(alignment, rotation)

    def _fresh(self, now_s: float) -> bool:
        required = (("tracker",) if self.config.require_tracker else ()) + (
            ("hand",) if self.config.require_hand else ())
        for kind in required:
            stream = self._streams.get(kind)
            if stream is None or not stream.packet.tracking_valid:
                self.disarm(f"{kind}_unavailable")
                return False
            if kind in self._recovery_required:
                self.disarm(self._recovery_required[kind])
                return False
            if now_s - stream.receipt_s > self.config.timeout_s:
                self.disarm(f"{kind}_stale")
                return False
        return True

    def _checked_hand_values(self, packet: HandPacket) -> tuple[float, ...]:
        by_name = dict(zip(packet.joint_names, packet.joint_positions_rad))
        for name, (lo, hi) in self.config.hand_joint_limits.items():
            value = by_name[name]
            if value < lo or value > hi:
                boundary = lo if value < lo else hi
                budget = (float32_limit_roundoff_budget(boundary)
                          if self.config.hand_limit_float32_roundoff else 0.0)
                if abs(value - boundary) > budget:
                    raise PacketError("hand_joint_limit")
                # Always retain the original exact physical boundary. Only the
                # derived target is normalized; recorded input values stay intact.
                by_name[name] = boundary
        return tuple(by_name[name] for name in self.config.hand_joint_names)

    def ingest(self, packet: Packet, now_s: float) -> bool:
        """Accept an already parsed packet; returns False on rejected input."""
        if not isinstance(packet, (TrackerPacket, HandPacket, ControlPacket)):
            self._reject_input("unparsed_packet")
            return False
        input_kind = "tracker" if isinstance(packet, TrackerPacket) else (
            "hand" if isinstance(packet, HandPacket) else None)
        try:
            packet = parse_packet(packet_to_dict(packet))
        except PacketError:
            self._reject_input("invalid_packet", input_kind)
            return False
        if not self._clock(now_s):
            return False
        # An input gap must latch even if snapshot was not called during the gap.
        if self.armed:
            self._fresh(now_s)
        if isinstance(packet, TrackerPacket) and not self.config.require_tracker:
            # An unselected Tracker must neither move the arm nor substitute
            # for fresh hand samples. Do not cache it as an anchor candidate.
            return True
        old = self._streams.get(packet.kind)
        identity_changed = old is not None and old.packet.identity != packet.identity
        frame_changed = isinstance(packet, TrackerPacket) and old is not None and (
            old.packet.frame != packet.frame)
        if identity_changed or frame_changed:
            self.disarm(f"{packet.kind}_reference_changed")
            old = None
        if old is not None:
            if packet.seq <= old.packet.seq or packet.source_time_s <= old.packet.source_time_s:
                self._reject_input(f"{packet.kind}_out_of_order", input_kind)
                return False
            clock_offset = now_s - packet.source_time_s
            if clock_offset - old.min_clock_offset_s > self.config.max_source_lag_s:
                self._reject_input(f"{packet.kind}_source_lag", input_kind)
                return False
            if clock_offset < old.min_clock_offset_s - self.config.max_source_lag_s:
                self._reject_input(f"{packet.kind}_source_clock_jump", input_kind)
                return False
        else:
            clock_offset = now_s - packet.source_time_s
        checked_clock_offset = min(clock_offset, old.min_clock_offset_s) if old else clock_offset
        if not packet.tracking_valid:
            self._streams[packet.kind] = _Stream(packet, now_s, checked_clock_offset)
            self._reject_input(f"{packet.kind}_tracking_invalid", input_kind)
            return False
        hand_values = None
        if isinstance(packet, HandPacket):
            try:
                hand_values = self._checked_hand_values(packet)
            except PacketError:
                # The envelope passed ordering/clock validation. Retain its
                # high-water marks, but never expose its rejected joint values.
                self._streams[packet.kind] = _Stream(packet, now_s, checked_clock_offset)
                self._reject_input("hand_joint_limit", "hand")
                return False
        if isinstance(packet, TrackerPacket) and old is not None and old.packet.tracking_valid:
            position, rotation = self._pose(packet)
            prev_position, prev_rotation = self._pose(old.packet)
            if math.dist(position, prev_position) > self.config.max_step_m:
                self._streams[packet.kind] = _Stream(packet, now_s, checked_clock_offset)
                self._reject_input("tracker_position_jump", "tracker")
                return False
            if quaternion_angle(rotation, prev_rotation) > self.config.max_step_angle_rad:
                self._streams[packet.kind] = _Stream(packet, now_s, checked_clock_offset)
                self._reject_input("tracker_rotation_jump", "tracker")
                return False
        self._streams[packet.kind] = _Stream(packet, now_s,
            checked_clock_offset, hand_values)
        if isinstance(packet, ControlPacket):
            if packet.action == "reset":
                self.reset()
            elif "handcapture" in packet.metadata or packet.source == "handcapture-adapter-pause":
                # A Hand Capture fault must invalidate old anchor candidates,
                # then require a newer valid sample AND a new local F8 edge.
                self._reject_input("handcapture_pause")
            else:
                self.disarm("remote_pause")
        elif self.armed and self.config.require_tracker and isinstance(packet, TrackerPacket):
            position, rotation = self._pose(packet)
            delta = tuple((a - b) * self.config.translation_scale
                          for a, b in zip(position, self._anchor_tracker[0]))
            if math.sqrt(sum(value * value for value in delta)) > self.config.max_offset_m:
                self._reject_input("tracker_anchor_displacement_limit", "tracker")
                return False
            self._target_position = tuple(a + b for a, b in zip(self._anchor_ee[0], delta))
            relative_rotation = quat_multiply(rotation, quat_inverse(self._anchor_tracker[1]))
            self._target_quaternion = (quat_multiply(relative_rotation, self._anchor_ee[1])
                                       if self.config.track_orientation else self._anchor_ee[1])
        elif self.armed and hand_values is not None:
            self._hand_target = hand_values
        # Clearing the recovery latch is not arming. The F8 edge remains local.
        self._recovery_required.pop(packet.kind, None)
        return True

    def arm(self, ee_position_m, ee_quaternion_xyzw, now_s: float) -> bool:
        """Local operator action; reanchor to CURRENT simulator EE pose."""
        if not self._clock(now_s) or not self._fresh(now_s):
            return False
        position = vector(ee_position_m, 3, "ee_position_m")
        rotation = unit_quaternion(ee_quaternion_xyzw)
        hand = self._streams.get("hand")
        hand_values = None
        if hand is not None and hand.packet.tracking_valid and now_s - hand.receipt_s <= self.config.timeout_s:
            try:
                # Same normalization as ingest; never reintroduce raw boundary
                # overshoot through local arm/reanchor after a pause or fault.
                hand_values = self._checked_hand_values(hand.packet)
            except PacketError:
                self._reject_input("hand_joint_limit", "hand")
                return False
        self._anchor_tracker = (self._pose(self._streams["tracker"].packet)
                                if self.config.require_tracker else None)
        self._anchor_ee = position, rotation
        self._target_position, self._target_quaternion = position, rotation
        if hand_values is not None:
            hand.hand_values = hand_values
            self._hand_target = hand_values
        self.armed = True
        self.reason = "armed_by_local_operator"
        return True

    def reanchor(self, ee_position_m, ee_quaternion_xyzw, now_s: float) -> bool:
        return self.arm(ee_position_m, ee_quaternion_xyzw, now_s)

    def snapshot(self, now_s: float) -> TeleopSnapshot:
        if self._clock(now_s) and self.armed:
            self._fresh(now_s)
        return TeleopSnapshot(self.armed, self.reason, self._target_position,
                             self._target_quaternion, self.config.hand_joint_names,
                             self._hand_target)
