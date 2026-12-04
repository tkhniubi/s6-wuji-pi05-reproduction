"""Simulation-only native OpenXR adaptation with independent arm/finger gates.

Raw source clocks are retained. Receipt age bounds local processing only; no
cross-machine clock synchronization or one-way network latency is claimed.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math
import time
import uuid

from .handcapture_vendor import load_vendor
from .protocol import SCHEMA, WUJI_JOINT_NAMES, finite_number, parse_packet, unit_quaternion

FRAME_SCHEMA = "focusvision.hand_capture.frame.v1"
META_SCHEMA = "focusvision.hand_capture.meta.v1"
INPUT_FRAME = "openxr_rh_xright_yup_zback"
MODES = ("arm-only", "hand-only", "arm-and-hand")
ARM_SOURCES = ("visual_wrist", "visual_palm")
MAX_AGE_S = .15
_CONTEXT = ("hand_active", "paused", "focused", "presence_known", "present", "context_valid")


def _integer(value, label, lower=0, upper=2**53-1):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{label} must be integer in [{lower},{upper}]")
    return value


def _pose(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be pose object")
    _integer(value.get("flags"), label + ".flags", upper=15)
    for key, axes in (("position", "xyz"), ("rotation", "xyzw")):
        numbers = value.get(key)
        if not isinstance(numbers, dict) or set(numbers) != set(axes):
            raise ValueError(f"{label}.{key} requires {axes}")
        for axis in axes:
            finite_number(numbers[axis], label + "." + key)
    radius = finite_number(value.get("radius"), label + ".radius")
    if not 0 <= radius <= .2:
        raise ValueError("invalid joint radius")


def validate_frame(frame):
    """Validate receiver/headset JSON as strictly as binary, without casting bools."""
    if not isinstance(frame, dict) or frame.get("schema") != FRAME_SCHEMA or frame.get("coordinate_convention") != INPUT_FRAME:
        raise ValueError("expected Hand Capture v1 native OpenXR frame")
    session = frame.get("session_id")
    if not isinstance(session, str) or uuid.UUID(hex=session).hex != session:
        raise ValueError("session_id must be canonical 32-character GUID hex")
    _integer(frame.get("frame_id"), "frame_id")
    _integer(frame.get("space_epoch"), "space_epoch", upper=2**32-1)
    _integer(frame.get("tracker_index"), "tracker_index", lower=-1, upper=4)
    _integer(frame.get("query_xr_time"), "query_xr_time", -(2**63), 2**63-1)
    for name in ("hand_result", "tracker_result"):
        _integer(frame.get(name), name, -(2**31), 2**31-1)
    for name in _CONTEXT:
        if type(frame.get(name)) is not bool:
            raise ValueError(f"{name} must be bool")
    read, send, age, head_time = (finite_number(frame.get(name), name) for name in
                                ("app_read_time", "send_time", "xr_anchor_age", "head_observation_time"))
    if read < 0 or send < read or not -1 <= head_time <= send:
        raise ValueError("invalid source application clocks")
    if frame["context_valid"] and (frame["query_xr_time"] <= 0 or not 0 <= age <= .2):
        raise ValueError("invalid query context")
    if not isinstance(frame.get("joints"), list) or len(frame["joints"]) != 26:
        raise ValueError("expected 26 OpenXR joints")
    for index, pose in enumerate(frame["joints"]):
        _pose(pose, f"joint{index}")
    _pose(frame.get("tracker"), "tracker")
    _pose(frame.get("head"), "head")
    if frame["tracker_index"] == -1:
        tracker = frame["tracker"]
        if (frame["tracker_result"] != -1 or tracker["flags"] != 0 or tracker["radius"] != 0
                or any(tracker["position"][key] != 0 for key in "xyz")
                or [tracker["rotation"][key] for key in "xyzw"] != [0, 0, 0, 1]):
            raise ValueError("disabled Tracker must be the exact empty reserved block")
    return frame


@dataclass(frozen=True)
class AdapterConfig:
    mode: str
    arm_source: str = "visual_wrist"
    max_age_s: float = MAX_AGE_S

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.arm_source == "tracker_extrinsic":
            raise ValueError("tracker_extrinsic is pending reviewed physical identity and measured extrinsics; select visual_wrist or visual_palm")
        if self.arm_source not in ARM_SOURCES:
            raise ValueError(f"arm_source must be one of {ARM_SOURCES}")
        if not 0 < finite_number(self.max_age_s, "max_age_s") <= MAX_AGE_S:
            raise ValueError("max_age_s must be in (0,0.15]")

    @property
    def require_arm(self):
        return self.mode != "hand-only"

    @property
    def require_hand(self):
        return self.mode != "arm-only"


class HandCaptureAdapter:
    def __init__(self, config, *, backend=None, clock=time.monotonic, replay=False):
        self.config = config
        if config.mode == "arm-only" and backend is not None:
            raise ValueError("arm-only must not initialize or use a retarget SDK")
        self.backend = backend
        self.clock = clock
        self.replay = replay
        self.vendor = load_vendor()
        self.previous = None
        self.retired_sessions = set()
        self.min_offset = None
        self.last_receipt = None
        self.last_frame = None
        self.last_frame_receipt = None
        self.control_session = uuid.uuid4().hex
        self.control_seq = 0
        self.backend_failed = False

    def _reset_backend(self):
        if self.backend is not None:
            try:
                self.backend.reset()
            except Exception as exc:
                # A broken algorithm must never prevent an outgoing pause.
                self.backend_failed = True
                return type(exc).__name__ + ": " + str(exc)[:256]
        return None

    def _metadata(self, frame, receipt, arm_valid, finger_valid, reason):
        return {"adapter_version": "handcapture-0.2.3-sim-4", "source_clock": "app_monotonic_seconds",
                "replay": self.replay, "handcapture": {
            "arm_source": self.config.arm_source, "mode": self.config.mode, "reason": reason,
            "query_xr_time": frame["query_xr_time"], "app_read_time": frame["app_read_time"],
            "send_time": frame["send_time"], "xr_anchor_age": frame["xr_anchor_age"],
            "receiver_monotonic_time": receipt, "tracker_index": frame["tracker_index"],
            "joint_flags": [p["flags"] for p in frame["joints"]],
            "tracker_flags": frame["tracker"]["flags"], "hand_result": frame["hand_result"],
            "tracker_result": frame["tracker_result"],
            "context_flags": sum(1 << i for i, key in enumerate(_CONTEXT) if frame[key]),
            "arm_pose_valid": arm_valid, "finger_valid": finger_valid}}

    def pause(self, reason, now_s, *, frame=None, arm_valid=False, finger_valid=False):
        """Pause only, never arm/reset. No stale sample accompanies a fault."""
        reset_error = self._reset_backend()
        now_s = finite_number(now_s, "pause receiver time")
        self.control_seq += 1
        frame_receipt = now_s if frame is not None else self.last_frame_receipt
        frame = frame if frame is not None else self.last_frame
        metadata = self._metadata(frame, frame_receipt, arm_valid, finger_valid, reason) if frame else {}
        # Even a first malformed datagram must invalidate the runner's prior
        # candidate from a previous bridge. Populate bounded evidence only if
        # available, otherwise the internal pause flag is supplied separately.
        packet = dict(schema=SCHEMA, kind="control", side="right", source="handcapture-adapter-pause",
                      session_id=self.control_session, space_epoch=0, seq=self.control_seq,
                      source_time_s=max(0., now_s), tracking_valid=True, action="pause", metadata=metadata)
        parse_packet(packet)
        result = {"accepted": False, "arm_pose_valid": arm_valid, "finger_valid": finger_valid,
                  "hand_reference_valid": False, "reason": reason, "packets": [packet]}
        if reset_error is not None:
            result["sdk_reset_error"] = reset_error
        return result

    def _sequence(self, frame, receipt):
        old = self.previous
        if self.last_receipt is not None and receipt < self.last_receipt:
            return "receiver_clock_regressed"
        self.last_receipt = receipt
        if frame["session_id"] in self.retired_sessions:
            return "retired_source_session"
        same_session = old is not None and old["session_id"] == frame["session_id"]
        if same_session and (frame["space_epoch"] < old["space_epoch"] or
                             frame["frame_id"] <= old["frame_id"] or
                             frame["query_xr_time"] <= old["query_xr_time"] or
                             frame["app_read_time"] <= old["app_read_time"] or
                             frame["send_time"] <= old["send_time"]):
            return "duplicate_or_regressed_source_clock"
        changed = old is not None and any(frame[key] != old[key] for key in
                    ("session_id", "space_epoch", "tracker_index"))
        if old is not None and not same_session:
            if len(self.retired_sessions) >= 64:
                return "source_session_budget_exhausted"
            self.retired_sessions.add(old["session_id"])
        offset = receipt - frame["app_read_time"]
        reason = None
        if changed:
            self.min_offset = offset
            reason = "source_context_changed"
        elif self.min_offset is not None and abs(offset-self.min_offset) > self.config.max_age_s:
            reason = "source_clock_jump_or_lag"
        elif same_session and frame["app_read_time"] - old["app_read_time"] > self.config.max_age_s:
            reason = "source_gap"
        self.previous = copy.deepcopy(frame)
        self.min_offset = min(offset, self.min_offset) if self.min_offset is not None else offset
        return reason

    def step(self, raw_frame, receipt_s, *, metadata_gate=None):
        """Adapt one frame; the live/file gateway supplies its context/version gate.

        Direct use tests frame semantics only and never authenticates an APK.
        The gate runs after sequence checks but before optional SDK computation.
        """
        frame = validate_frame(raw_frame)
        receipt = finite_number(receipt_s, "receiver_monotonic_time")
        if receipt < 0:
            raise ValueError("receiver time must be nonnegative")
        self.last_frame = copy.deepcopy(frame)
        self.last_frame_receipt = receipt
        reason = self._sequence(frame, receipt)
        if reason:
            return self.pause(reason, receipt, frame=frame)
        if metadata_gate is not None:
            reason = metadata_gate(frame)
            if reason:
                return self.pause(reason, receipt, frame=frame)
        if frame["tracker_index"] == -1 and self.config.arm_source != "visual_wrist":
            return self.pause("hand_only_contract_requires_visual_wrist", receipt, frame=frame)
        context = self.vendor.usable(frame)
        index = 1 if self.config.arm_source == "visual_wrist" else 0
        pose = frame["joints"][index]
        arm_valid = context and pose["flags"] == 15
        rotation = None
        if arm_valid:
            try:
                rotation = unit_quaternion([pose["rotation"][key] for key in "xyzw"])
            except ValueError:
                arm_valid = False
        points = None
        finger_valid = False
        try:
            points = self.vendor.keypoints(frame)
            for index in self.vendor.MP_INDICES:
                unit_quaternion([frame["joints"][index]["rotation"][key] for key in "xyzw"])
            finger_valid = True
        except (ValueError, TypeError, KeyError):
            pass
        if not context or (self.config.require_arm and not arm_valid) or (self.config.require_hand and not finger_valid):
            return self.pause("required_input_invalid", receipt, frame=frame,
                              arm_valid=arm_valid, finger_valid=finger_valid)
        if frame["send_time"] - frame["app_read_time"] > self.config.max_age_s:
            return self.pause("source_processing_stale", receipt, frame=frame,
                              arm_valid=arm_valid, finger_valid=finger_valid)
        if not self.replay and not 0 <= self.clock() - receipt <= self.config.max_age_s:
            return self.pause("receiver_sample_stale", receipt, frame=frame,
                              arm_valid=arm_valid, finger_valid=finger_valid)
        angles = None
        if self.config.require_hand:
            if self.backend_failed:
                return self.pause("retarget_backend_reset_failed", receipt, frame=frame,
                                  arm_valid=arm_valid, finger_valid=finger_valid)
            if self.backend is None:
                return self.pause("retarget_sdk_disabled", receipt, frame=frame,
                                  arm_valid=arm_valid, finger_valid=finger_valid)
            started = self.clock()
            try:
                output = list(self.backend.step(points))
                if any(isinstance(value, bool) or type(value).__name__ == "bool_" for value in output):
                    raise ValueError("SDK angles must not be booleans")
                angles = [finite_number(float(value), "SDK angle") for value in output]
                if len(angles) != 20 or any(abs(value) > 4*math.pi for value in angles):
                    raise ValueError("SDK must return 20 finite structural-range robot angles")
            except Exception as exc:
                result = self.pause("retarget_sdk_error", receipt, frame=frame,
                                    arm_valid=arm_valid, finger_valid=finger_valid)
                result["sdk_error"] = type(exc).__name__ + ": " + str(exc)[:256]
                return result
            if self.clock() - started > self.config.max_age_s or (
                    not self.replay and not 0 <= self.clock() - receipt <= self.config.max_age_s):
                return self.pause("retarget_output_stale", receipt, frame=frame,
                                  arm_valid=arm_valid, finger_valid=finger_valid)
        metadata = self._metadata(frame, receipt, arm_valid, finger_valid, "valid_reference")
        common = dict(schema=SCHEMA, side="right", source="handcapture-" + self.config.arm_source,
                      session_id=frame["session_id"], space_epoch=frame["space_epoch"],
                      seq=frame["frame_id"], source_time_s=frame["app_read_time"],
                      tracking_valid=True, metadata=metadata)
        packets = []
        if self.config.require_arm:
            packets.append(dict(common, kind="tracker", frame=INPUT_FRAME,
                position_m=[pose["position"][key] for key in "xyz"], quaternion_xyzw=list(rotation)))
        if self.config.require_hand:
            packets.append(dict(common, kind="hand", joint_names=list(WUJI_JOINT_NAMES), joint_positions_rad=angles))
        for packet in packets:
            parse_packet(packet)
        return {"accepted": True, "arm_pose_valid": arm_valid, "finger_valid": finger_valid,
                "hand_reference_valid": angles is not None, "reason": "valid_reference", "packets": packets}
