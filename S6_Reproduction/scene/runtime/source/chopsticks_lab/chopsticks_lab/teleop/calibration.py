"""Strict, data-only Tracker configuration for the simulation relative mapper.

The input pose is converted ONCE by tracker_pose_in_sim: Unity (right, up,
forward) becomes right-handed (forward, left, up). The local offset is expressed
in those converted Tracker-local axes, not in raw Unity axes and NOT APK r_th.
For converted (p,R), offset (r,Q) and alignment A, mapping uses
    p_control = A (p + R r), R_control = A R Q.
The existing mapper then anchors this pose AND the current physical r_mount
pose at F8 press. translation_scale acts on subsequent position differences.
measurement.tracker_offset_measured declares BOTH position and orientation of
Tracker->control were measured; alignment_measured covers the world alignment.
An evidence identifier is a declaration, never independently verified truth.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

SCHEMA = "chopsticks.tracker_calibration.v1"
INPUT_FRAME = "unity_lh_yup"
OPENXR_INPUT_FRAME = "openxr_rh_xright_yup_zback"
OPENXR_OFFSET_FRAME = "visual_local_rh_forward_left_up_after_openxr_rotation"
OFFSET_FRAME = "tracker_local_rh_forward_left_up_after_unity_conversion"
ALIGNMENT_FRAME = "converted_tracker_world_to_sim_world"
UNMEASURED = "UNCALIBRATED_TRACKER_ORIGIN"
MEASURED = "MEASURED_DECLARATION"
MAX_BYTES = 16384
MAX_OFFSET_M = .5
QUATERNION_NORM_TOLERANCE = 1e-6
_FIELDS = {"schema", "configuration_id", "control_body", "input_frame", "offset_frame",
    "alignment_frame", "alignment_quaternion_xyzw", "tracker_to_control_position_m",
    "tracker_to_control_quaternion_xyzw", "translation_scale", "calibration_status",
    "confidence_status", "measurement"}


class CalibrationError(ValueError):
    pass


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != expected:
        raise CalibrationError(f"{label} requires exactly {sorted(expected)}")


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalibrationError(f"{label} must be a finite number, not bool")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise CalibrationError(f"{label} must be finite") from exc
    if not math.isfinite(value):
        raise CalibrationError(f"{label} must be finite")
    return value


def _vector(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise CalibrationError(f"{label} requires a JSON array of {length} numbers")
    return tuple(_number(v, label) for v in value)


def _quaternion(value, label):
    values = _vector(value, 4, label)
    norm = math.hypot(*values)
    if not math.isfinite(norm) or abs(norm-1.) > QUATERNION_NORM_TOLERANCE:
        raise CalibrationError(f"{label} must be unit xyzw quaternion within 1e-6")
    return tuple(v/norm for v in values)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CalibrationError(f"duplicate configuration key: {key}")
        result[key] = value
    return result


def _bad_constant(value):
    raise CalibrationError(f"nonfinite JSON constant: {value}")


@dataclass(frozen=True)
class TrackerCalibration:
    configuration_id: str
    source_path: str
    source_sha256: str
    declaration_json: str
    alignment_quaternion_xyzw: tuple[float, float, float, float]
    tracker_to_control_position_m: tuple[float, float, float]
    tracker_to_control_quaternion_xyzw: tuple[float, float, float, float]
    translation_scale: float

    def mapping_kwargs(self):
        return {name: getattr(self, name) for name in ("alignment_quaternion_xyzw",
            "tracker_to_control_position_m", "tracker_to_control_quaternion_xyzw", "translation_scale")}

    def metadata(self):
        native = json.loads(self.declaration_json)["input_frame"] == OPENXR_INPUT_FRAME
        return {"configuration_provided": True, "configuration_id": self.configuration_id,
            "source_path": self.source_path, "source_sha256": self.source_sha256,
            "declaration": json.loads(self.declaration_json),
            # EpisodeWriter deliberately accepts JSON-native arrays only. Keep
            # immutable tuples for MappingConfig, but publish independent lists
            # at this recording boundary (json.dumps alone hides this mismatch).
            "effective_mapping": {key: list(value) if isinstance(value, tuple) else value
                                  for key, value in self.mapping_kwargs().items()},
            "unit_quaternion_normalization_tolerance": QUATERNION_NORM_TOLERANCE,
            "measurement_claim_independently_verified": False, "usable_for_robot_safety": False,
            "coordinate_conversion": ("ONCE_NATIVE_OPENXR_PROPER_ROTATION_BEFORE_LOCAL_OFFSET_THEN_WORLD_ALIGNMENT" if native else
                                      "ONCE_UNITY_LH_TO_RH_BEFORE_LOCAL_OFFSET_THEN_WORLD_ALIGNMENT"),
            "anchor_policy": "CURRENT_TRACKER_CONTROL_POSE_AND_CURRENT_PHYSICAL_R_MOUNT_AT_LOCAL_F8"}


def load_tracker_calibration(path):
    """Read at most 16 KiB from a regular file; no imports of Kit/network/SDK."""
    path = Path(path).resolve()
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_BYTES:
            raise CalibrationError("calibration must be a nonempty regular file of at most 16384 bytes")
        raw = stream.read(MAX_BYTES+1)
        after = os.fstat(stream.fileno())
        if len(raw) > MAX_BYTES or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise CalibrationError("calibration changed while reading or exceeded byte limit")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_bad_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise CalibrationError(f"invalid calibration JSON: {exc}") from exc
    _keys(data, _FIELDS, "calibration")
    input_frame = data["input_frame"]
    if input_frame not in (INPUT_FRAME, OPENXR_INPUT_FRAME):
        raise CalibrationError("unsupported calibration input_frame")
    offset_frame = OPENXR_OFFSET_FRAME if input_frame == OPENXR_INPUT_FRAME else OFFSET_FRAME
    for field, expected in (("schema", SCHEMA), ("control_body", "r_mount"),
                            ("offset_frame", offset_frame), ("alignment_frame", ALIGNMENT_FRAME),
                            ("confidence_status", "UNVERIFIED")):
        if data[field] != expected:
            raise CalibrationError(f"{field} must be {expected!r}")
    identifier = data["configuration_id"]
    if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", identifier):
        raise CalibrationError("configuration_id must be a 1-128 character ASCII identifier")
    alignment = _quaternion(data["alignment_quaternion_xyzw"], "alignment_quaternion_xyzw")
    offset = _vector(data["tracker_to_control_position_m"], 3, "tracker_to_control_position_m")
    rotation = _quaternion(data["tracker_to_control_quaternion_xyzw"], "tracker_to_control_quaternion_xyzw")
    if math.hypot(*offset) > MAX_OFFSET_M:
        raise CalibrationError("tracker-local control offset must have length <= 0.5 m")
    scale = _number(data["translation_scale"], "translation_scale")
    if not 0. < scale <= 1.:
        raise CalibrationError("translation_scale must be in (0,1]; no motion amplification")
    measurement = data["measurement"]
    _keys(measurement, {"tracker_offset_measured", "alignment_measured", "evidence_id"}, "measurement")
    for name in ("tracker_offset_measured", "alignment_measured"):
        if type(measurement[name]) is not bool:
            raise CalibrationError(f"measurement.{name} must be boolean")
    evidence = measurement["evidence_id"]
    status = data["calibration_status"]
    if status == UNMEASURED:
        if measurement["tracker_offset_measured"] or measurement["alignment_measured"] or evidence is not None:
            raise CalibrationError("uncalibrated tracker origin must declare no measurements/evidence")
        if offset != (0., 0., 0.) or alignment[:3] != (0., 0., 0.) or rotation[:3] != (0., 0., 0.):
            raise CalibrationError("uncalibrated tracker origin requires zero offset and identity rotations")
    elif status == MEASURED:
        if not measurement["tracker_offset_measured"] or not measurement["alignment_measured"] or (
                not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 256 or
                any(ord(c) < 32 for c in evidence)):
            raise CalibrationError("measured declaration requires offset+alignment measurements and a nonempty evidence_id")
    else:
        raise CalibrationError("unsupported calibration_status")
    return TrackerCalibration(identifier, str(path), hashlib.sha256(raw).hexdigest(),
        json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")),
        alignment, offset, rotation, scale)


def resolve_tracker_calibration(path, *, mode, hand_only):
    """Runner preflight policy; call BEFORE AppLauncher construction."""
    if mode not in ("hold", "synthetic", "replay", "udp") or type(hand_only) is not bool:
        raise CalibrationError("invalid runner mode or hand_only flag")
    if path is not None:
        if hand_only:
            raise CalibrationError("hand-only does not use Tracker calibration; remove --tracker-calibration")
        if mode not in ("replay", "udp"):
            raise CalibrationError("explicit Unity Tracker calibration supports UDP/replay, not synthetic sim-world input")
        return load_tracker_calibration(path)
    if mode == "udp" and not hand_only:
        raise CalibrationError("UDP Tracker control requires --tracker-calibration (measured declaration or explicit uncalibrated tracker-origin simulation configuration)")
    return None


def tracker_frame_matches(calibration, packet_frame):
    """Never apply Unity calibration to already-converted sim poses or APK r_th."""
    return calibration is None or packet_frame == json.loads(calibration.declaration_json)["input_frame"]
