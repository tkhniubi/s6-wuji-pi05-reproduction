"""Bounded UDP 9001 capture; explicit localhost simulation forwarding only.

Replay reads bounded regular files and never opens a socket. Metadata is kept
as evidence; Tracker metadata never supplies a visual pose or finger joints.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import ipaddress
import json
import os
from pathlib import Path
import socket
import stat
import struct
import time
import uuid

from .handcapture_adapter import AdapterConfig, FRAME_SCHEMA, META_SCHEMA, HandCaptureAdapter
from .handcapture_vendor import HAND_ONLY_VERSIONS, SUPPORTED_APP_VERSIONS, create_sdk_backend
from .protocol import finite_number
from .handcapture_quality import FrameQuality

MAX_DATAGRAM_BYTES = 1200
MAX_UDP_BYTES = 65535
MAX_LINE_BYTES = 32768
DEFAULT_BYTES = 134217728
MAX_REPLAY_BYTES = 268435456


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def _bad_constant(value):
    raise ValueError("nonfinite JSON constant")


def strict_json(raw):
    result = json.loads(raw, object_pairs_hook=_unique, parse_constant=_bad_constant)
    if not isinstance(result, dict):
        raise ValueError("JSON record must be an object")
    return result


def _encoded(value):
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


@dataclass(frozen=True)
class GatewayConfig:
    output: Path
    source_ip: str
    bind: str
    mode: str
    arm_source: str = "visual_wrist"
    port: int = 9001
    duration: float = 60.
    max_packets: int = 10000
    max_bytes: int = DEFAULT_BYTES
    forward_sim: bool = False
    retarget_sdk: bool = False

    def __post_init__(self):
        AdapterConfig(self.mode, self.arm_source)
        for name in ("source_ip", "bind"):
            value = getattr(self, name)
            address = ipaddress.IPv4Address(value)
            if str(address) != value or address.is_multicast:
                raise ValueError(f"{name} must be canonical unicast IPv4")
            if name == "source_ip" and address.is_unspecified:
                raise ValueError("source_ip allowlist cannot contain an unspecified address")
        for name, lower, upper in (("port", 0, 65535), ("max_packets", 1, 100000),
                                   ("max_bytes", 1024, MAX_REPLAY_BYTES)):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be integer in [{lower},{upper}]")
        if not 0 < finite_number(self.duration, "duration") <= 300:
            raise ValueError("duration must be in (0,300] seconds")
        if type(self.forward_sim) is not bool or type(self.retarget_sdk) is not bool:
            raise ValueError("forward_sim and retarget_sdk must be bool")
        if self.mode == "arm-only" and self.retarget_sdk:
            raise ValueError("arm-only cannot enable retarget SDK")
        if self.forward_sim and self.mode != "arm-only" and not self.retarget_sdk:
            raise ValueError("hand forwarding requires explicit --retarget-sdk")
        if self.port in (8766, 9000):
            raise ValueError("Hand Capture must not bind existing 9000/8766 inputs")


class _Capture:
    def __init__(self, config, *, backend=None, clock=time.monotonic, replay=False):
        self.config = config
        self.clock = clock
        self.replay = replay
        self.output = Path(config.output)
        if not self.output.parent.is_dir():
            raise ValueError("output parent must already exist")
        # Resolve optional SDK before any socket or output. No fallback backend.
        if backend is not None and not config.retarget_sdk:
            raise ValueError("backend requires explicit retarget_sdk")
        if config.retarget_sdk and backend is None:
            backend = create_sdk_backend()
        self.adapter = HandCaptureAdapter(AdapterConfig(config.mode, config.arm_source),
                                         backend=backend, clock=clock, replay=replay)
        self.output.mkdir(exist_ok=False)
        self.raw = (self.output / "raw.jsonl").open("xb")
        self.references = (self.output / "references.jsonl").open("xb")
        self.sender = None
        self.stats = {"schema": "chopsticks.handcapture.capture_summary.v1", "replay": replay,
            "mode": config.mode, "arm_source": config.arm_source, "forward_sim": config.forward_sim,
            "retarget_sdk": config.retarget_sdk, "datagrams": 0, "frames": 0, "metadata": 0,
            "wrong_source": 0, "malformed": 0, "events": 0, "valid_references": 0, "arm_pose_valid": 0,
            "finger_valid": 0, "pauses": 0, "sent_packets": 0, "input_bytes": 0,
            "recorded_bytes": 0, "max_arrival_gap_s": 0., "stop_reason": "duration",
            "simulation_destination": ["127.0.0.1", 8766] if config.forward_sim else None,
            "automatic_arm": False, "hardware_commands_sent": 0,
            "source_ip_allowlist": [config.source_ip],
            "bind": config.bind, "port": config.port, "requested_duration_s": config.duration,
            "max_packets": config.max_packets, "max_bytes_per_payload_budget": config.max_bytes,
            "reason_counts": {},
            "scope": "offline_or_application_pose_observations;not_device_or_motion_acceptance"}
        self.previous_arrival = None
        self.quality = FrameQuality()
        self.metadata_identity = None
        self.metadata_frame = -1
        self.metadata_context = None
        self.metadata_version = None
        self.context_app_version = None
        self.metadata_blocked_reason = None
        self.pending_metadata = None  # One pre-frame record only, never an unbounded cache.
        self.stats.update(supported_app_versions=sorted(SUPPORTED_APP_VERSIONS),
                          version_metadata_required=True, version_metadata_authenticated=False,
                          metadata_ignored=0, metadata_version_rejections=0)

    def _write(self, stream, value):
        raw = _encoded(value)
        if self.stats["recorded_bytes"] + len(raw) > self.config.max_bytes:
            self.stats["stop_reason"] = "max_recorded_bytes"
            return False
        stream.write(raw)
        stream.flush()
        self.stats["recorded_bytes"] += len(raw)
        return True

    def emit(self, result, receipt):
        evidence = {"app_version": self.metadata_version,
                    "context": list(self.metadata_context) if self.metadata_context else None,
                    "metadata_frame_id": self.metadata_frame,
                    "compatible_metadata_observed": self.metadata_version is not None,
                    "authenticated": False}
        result["source_version_evidence"] = evidence
        if not self._write(self.references, {"receiver_monotonic_time": receipt, **result}):
            return False
        self.stats["pauses"] += not result["accepted"]
        self.stats["valid_references"] += result["accepted"]
        self.stats["arm_pose_valid"] += result["arm_pose_valid"]
        self.stats["finger_valid"] += result["finger_valid"]
        reasons = self.stats["reason_counts"]
        reason = result["reason"]
        reasons[reason] = reasons.get(reason, 0) + 1
        if self.sender is not None:
            for packet in result["packets"]:
                self.sender.sendto(_encoded(packet), ("127.0.0.1", 8766))
                self.stats["sent_packets"] += 1
        return True

    def datagram(self, data, address, receipt):
        self.stats["datagrams"] += 1
        self.stats["input_bytes"] += len(data)
        if self.stats["input_bytes"] > self.config.max_bytes:
            self.stats["stop_reason"] = "max_input_bytes"
            return False
        if address[0] != self.config.source_ip:
            self.stats["wrong_source"] += 1
            return True
        try:
            if len(data) > MAX_DATAGRAM_BYTES:
                raise ValueError("oversized Hand Capture datagram")
            if data.startswith(b"{"):
                frame = strict_json(data)
                if frame.get("schema") != META_SCHEMA:
                    raise ValueError("unexpected Hand Capture metadata schema")
                # Context must be inspected before app_version: delayed metadata
                # from another session must not revoke a current association.
            else:
                frame = self.adapter.vendor.decode(data)
            return self.record(frame, receipt, address=address, wire=data)
        except (ValueError, TypeError, KeyError, AttributeError, struct.error, UnicodeError, RecursionError) as exc:
            self.stats["malformed"] += 1
            self.metadata_version = None
            self.pending_metadata = None
            result = self.adapter.pause("malformed_source_packet", receipt)
            result["error"] = type(exc).__name__ + ": " + str(exc)[:256]
            return self.emit(result, receipt)

    def record(self, frame, receipt, *, address=None, wire=None):
        envelope = {"schema": "chopsticks.handcapture.raw.v1", "receive_index": self.stats["datagrams"],
                    "source_ip": address[0] if address else self.config.source_ip,
                    "source_port": address[1] if address else None,
                    "receiver_monotonic_time": receipt, "payload": frame}
        if wire is not None:
            envelope["wire_base64"] = base64.b64encode(wire).decode("ascii")
        if not self._write(self.raw, envelope):
            return False
        if frame.get("schema") == META_SCHEMA:
            self.stats["metadata"] += 1
            return self._metadata(frame, receipt)
        if frame.get("schema") != FRAME_SCHEMA:
            # SessionDiagnostics take_stop/runtime events are local evidence,
            # never pose input or a source of current-time tracking samples.
            if self.replay:
                self.stats["events"] += 1
                return True
            raise ValueError("unexpected Hand Capture schema")
        self.stats["frames"] += 1
        if self.previous_arrival is not None:
            self.stats["max_arrival_gap_s"] = max(self.stats["max_arrival_gap_s"], receipt-self.previous_arrival)
        self.previous_arrival = receipt
        processing_started = time.monotonic()
        result = self.adapter.step(frame, receipt, metadata_gate=self._version_gate)
        processing_s = time.monotonic()-processing_started
        self.quality.observe(frame, result, receipt, processing_s)
        result["source_frame_evidence"] = {key: frame[key] for key in
            ("session_id", "space_epoch", "frame_id", "app_read_time", "query_xr_time", "send_time")}
        result["adapter_processing_wall_s"] = processing_s
        return self.emit(result, receipt)

    @staticmethod
    def _context(frame):
        return tuple(frame.get(key) for key in ("session_id", "space_epoch", "tracker_index"))

    def _set_metadata_context(self, context):
        if context != self.metadata_context:
            self.metadata_context = context
            self.metadata_frame = -1
            self.metadata_identity = None
            self.metadata_version = None
            self.context_app_version = None
            self.metadata_blocked_reason = None

    def _version_gate(self, frame):
        # Called only after the adapter has accepted the source sequence. An
        # old/reordered frame cannot switch or erase the current metadata gate.
        context = self._context(frame)
        self._set_metadata_context(context)
        if self.pending_metadata is not None:
            pending, self.pending_metadata = self.pending_metadata, None
            if self._context(pending) == context:
                self._associate_metadata(pending)
        if self.metadata_blocked_reason:
            return self.metadata_blocked_reason
        if self.metadata_version is None:
            return "source_version_metadata_required"
        if (self.metadata_version in HAND_ONLY_VERSIONS) != (frame["tracker_index"] == -1):
            return "source_version_tracker_contract_mismatch"
        if self.metadata_version in HAND_ONLY_VERSIONS and self.config.arm_source != "visual_wrist":
            return "hand_only_contract_requires_visual_wrist"
        if frame["frame_id"] < self.metadata_frame:
            return "source_version_metadata_ahead_of_frame"
        return None

    def _associate_metadata(self, frame):
        self.metadata_identity = tuple(frame.get(key) for key in
            ("session_id", "space_epoch", "tracker_index", "source_device_id", "reported_serial", "tracker_path"))
        self.metadata_frame = frame["frame_id"]
        self.metadata_version = frame["app_version"]
        self.context_app_version = frame["app_version"]
        self.metadata_blocked_reason = None

    def _metadata(self, frame, receipt):
        # Binary FHC1 version=1 is a wire layout, NOT an app_version. Require
        # explicitly supported metadata in this frame's session/space/device.
        previous = self.adapter.previous
        context = self._context(frame)
        if previous is not None and context != self._context(previous):
            self.stats["metadata_ignored"] += 1
            return True
        session, epoch, index = context
        if (not isinstance(session, str) or uuid.UUID(hex=session).hex != session
                or type(epoch) is not int or not 0 <= epoch < 2**32
                or type(index) is not int or not -1 <= index < 5):
            raise ValueError("invalid metadata source context")
        self._set_metadata_context(context)
        seq = frame.get("frame_id")
        if type(seq) is not int or not 0 <= seq < 2**53:
            raise ValueError("invalid metadata frame_id")
        if (previous is not None and seq < previous["frame_id"]) or seq <= self.metadata_frame:
            self.stats["metadata_ignored"] += 1
            return True
        version = frame.get("app_version")
        if not isinstance(version, str) or version not in SUPPORTED_APP_VERSIONS:
            self.metadata_version = None
            self.pending_metadata = None
            self.stats["metadata_version_rejections"] += 1
            return self.emit(self.adapter.pause("source_app_version_unsupported", receipt), receipt)
        if frame.get("coordinate_convention") != "openxr_rh_xright_yup_zback":
            raise ValueError("invalid metadata coordinate convention")
        identity = tuple(frame.get(key) for key in
                         ("session_id", "space_epoch", "tracker_index", "source_device_id", "reported_serial", "tracker_path"))
        if any(not isinstance(value, (str, int, type(None))) or isinstance(value, bool) for value in identity):
            raise ValueError("invalid metadata identity types")
        if self.context_app_version is not None and version != self.context_app_version:
            self.metadata_version = None
            self.metadata_blocked_reason = "source_app_version_changed_in_context"
            return self.emit(self.adapter.pause(self.metadata_blocked_reason, receipt), receipt)
        if self.metadata_blocked_reason:
            return self.emit(self.adapter.pause(self.metadata_blocked_reason, receipt), receipt)
        # Versions 022/023 reserve the Tracker block and mandate wrist1. Check
        # exact types, not Python's True == 1; no legacy field can supply a pose.
        if version in HAND_ONLY_VERSIONS:
            expected = {"capture_mode": "hand_only", "arm_pose_source": "visual_wrist",
                        "arm_joint_index": 1, "tracker_enabled": False, "tracker_index": -1}
            if any(type(frame.get(key)) is not type(value) or frame[key] != value
                   for key, value in expected.items()):
                raise ValueError("invalid fixed hand-only metadata contract")
        elif index < 0:
            raise ValueError("legacy app metadata cannot declare disabled Tracker index")
        if previous is None:
            self.pending_metadata = dict(frame)
            return True
        changed = self.metadata_identity is not None and identity != self.metadata_identity
        self._associate_metadata(frame)
        if changed:
            return self.emit(self.adapter.pause("source_identity_changed", receipt), receipt)
        return True

    def close(self, started, error=None):
        try:
            # Always send final pause, including output-limit/error exits. Do
            # not let a full recording budget suppress the safety datagram.
            if self.sender is not None:
                result = self.adapter.pause("bridge_stopped", self.clock())
                for packet in result["packets"]:
                    self.sender.sendto(_encoded(packet), ("127.0.0.1", 8766))
                    self.stats["sent_packets"] += 1
        finally:
            self.raw.close()
            self.references.close()
            if self.sender is not None:
                self.sender.close()
            self.stats["elapsed_wall_s"] = self.clock()-started
            self.stats["last_compatible_app_version"] = self.metadata_version
            self.stats["last_metadata_context"] = list(self.metadata_context) if self.metadata_context else None
            count = self.stats["frames"]
            elapsed = self.stats["elapsed_wall_s"]
            self.stats["frame_arrival_hz"] = count/elapsed if elapsed > 0 and not self.replay else None
            self.stats["arm_pose_valid_fraction"] = self.stats["arm_pose_valid"]/count if count else None
            self.stats["finger_valid_fraction"] = self.stats["finger_valid"]/count if count else None
            self.stats["frame_quality"] = self.quality.summary(elapsed, replay=self.replay,
                now_s=None if self.replay else self.clock())
            self.stats["recorded_bytes_per_frame_including_metadata"] = self.stats["recorded_bytes"]/count if count else None
            if error is not None:
                self.stats.update(stop_reason="error", error=type(error).__name__ + ": " + str(error)[:256])
            with (self.output / "summary.json").open("x", encoding="utf-8") as stream:
                json.dump(self.stats, stream, allow_nan=False, indent=2)


def run_gateway(config, *, backend=None, on_ready=None, on_progress=None):
    capture = _Capture(config, backend=backend)
    started = time.monotonic()
    error = None
    last_report = started
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind((config.bind, config.port))
            receiver.settimeout(min(.05, config.duration))
            if config.forward_sim:
                capture.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                capture.emit(capture.adapter.pause("bridge_started", time.monotonic()), time.monotonic())
            if on_ready:
                on_ready(receiver.getsockname())
            while time.monotonic()-started < config.duration:
                progress_now = time.monotonic()
                if on_progress and progress_now-last_report >= 2.:
                    quality = capture.quality.summary(progress_now-started, now_s=progress_now)
                    on_progress({"status": "HANDCAPTURE_QUALITY", "elapsed_wall_s": progress_now-started,
                        "app_version": capture.metadata_version, "forward_sim": config.forward_sim,
                        "datagrams": capture.stats["datagrams"], "malformed": capture.stats["malformed"],
                        "rx_hz": quality["frame_observation_hz_over_capture_wall"],
                        "arm_hz": quality["arm_eligible_hz_over_capture_wall"],
                        "finger_hz": quality["finger_eligible_hz_over_capture_wall"],
                        "reference_hz": quality["accepted_reference_hz_over_capture_wall"],
                        "last_reason": quality["last_frame_reason"],
                        "context_issues": quality["last_context_issues"],
                        "last_frame_age_s": quality["last_frame_age_s"],
                        "recent_rates": quality["recent_rates"],
                        "rate_scope": "CAPTURE_WALL_AVERAGE_APPLICATION_OBSERVATIONS_NOT_SENSOR_HZ"})
                    last_report = progress_now
                if capture.stats["datagrams"] >= config.max_packets:
                    capture.stats["stop_reason"] = "max_packets"
                    break
                try:
                    # Read at most one UDP datagram so the input byte budget
                    # counts oversized traffic honestly; decode still caps1200.
                    data, address = receiver.recvfrom(MAX_UDP_BYTES)
                except socket.timeout:
                    continue
                if not capture.datagram(data, address, time.monotonic()):
                    break
    except BaseException as exc:
        error = exc
        raise
    finally:
        capture.close(started, error)
    return capture.stats


def replay_gateway(config, path, *, backend=None):
    """Read receiver envelopes or decoded frame/headset JSONL; never a socket."""
    if config.forward_sim:
        raise ValueError("offline replay forbids --forward-sim and opens no socket")
    descriptor = os.open(Path(path), os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(descriptor, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_REPLAY_BYTES:
            raise ValueError("replay requires nonempty regular JSONL file of at most 256 MiB")
        capture = _Capture(config, backend=backend, replay=True)
        started = time.monotonic()
        first_receipt = None
        read_bytes = 0
        error = None
        try:
            while True:
                if capture.stats["datagrams"] >= config.max_packets:
                    capture.stats["stop_reason"] = "max_packets"
                    break
                line = source.readline(MAX_LINE_BYTES+1)
                if not line:
                    capture.stats["stop_reason"] = "eof"
                    break
                read_bytes += len(line)
                if len(line) > MAX_LINE_BYTES or read_bytes > config.max_bytes:
                    raise ValueError("replay line/file byte budget exceeded")
                item = strict_json(line)
                frame = item.get("payload", item)
                if not isinstance(frame, dict):
                    raise ValueError("replay payload must be object")
                capture.stats["datagrams"] += 1
                capture.stats["input_bytes"] += len(line)
                if item.get("source_ip", config.source_ip) != config.source_ip:
                    capture.stats["wrong_source"] += 1
                    continue
                # Preserve recorded local arrival if present. Headset-only
                # records use source time as an OFFLINE timeline, not live age.
                receipt = finite_number(item.get("receiver_monotonic_time",
                                        frame.get("receiver_monotonic_time", frame.get("app_read_time", 0.))),
                                        "recorded receiver timeline")
                is_frame = frame.get("schema") == FRAME_SCHEMA
                if is_frame and first_receipt is None:
                    first_receipt = receipt
                if is_frame and receipt-first_receipt > config.duration:
                    capture.stats["stop_reason"] = "recorded_duration"
                    break
                if not capture.record(frame, receipt):
                    break
            after = os.fstat(source.fileno())
            if (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("replay file changed while reading")
        except BaseException as exc:
            error = exc
            raise
        finally:
            capture.close(started, error)
        return capture.stats
