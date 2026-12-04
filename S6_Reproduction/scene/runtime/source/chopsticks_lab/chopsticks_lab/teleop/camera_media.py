"""Opt-in Isaac Lab RGB-pair bridge to the frozen 0.2.3 loopback publisher.

No SDK, Isaac or network is initialized by import. This is a video output, not
a control-health interlock. Sending bytes does not prove headset decoding.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import stat
import tempfile
import time
import uuid

from .apk_vendor import PROJECT_ROOT, _module

DELIVERY_ROOT = PROJECT_ROOT / "vendor/vivewuji/deliverables/focusvision-handcapture/0.2.3"
PUBLISHER_SHA256 = "e73449cc971e869c30a4dc658cf4964324a664b2ec2fa6cd7c429c1146c9aeda"
MANIFEST_SHA256 = "1529432d64326b443b8396aeca103175c5aed08e56b5063d1fc9c35de23d3206"
DEFAULT_EPOCH_STATE = PROJECT_ROOT / ".local/sim_video_epoch.json"
MAX_EPOCH = 2**31 - 1
MAX_SEQUENCE = 2**53 - 1
EPOCH_BLOCK = 256
STATE_SCHEMA = "chopsticks.sim_video_epoch.v1"


def load_publisher(root=DELIVERY_ROOT):
    """Verify the reviewed media source without importing the hand SDK wrapper."""
    root = Path(root)
    raw = (root / "MANIFEST.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("video delivery manifest hash mismatch")
    manifest = json.loads(raw)
    expected = next(entry for entry in manifest["files"]
                    if entry["path"] == "sim_video/frame_publisher.py")
    path = root / "sim_video/frame_publisher.py"
    data = path.read_bytes()
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError("frozen video publisher changed")
    return _module(path, "sim_video_frame_publisher_023", PUBLISHER_SHA256)


def _port(port):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("media port must be an integer in 1..65535")
    return port


def _regular_owned(fd):
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_uid != os.getuid() or info.st_mode & 0o022):
        raise ValueError("epoch files must be owned regular files, not writable by others")


def _lock_state(path):
    path = Path(path).absolute()
    if not path.parent.is_dir():
        raise FileNotFoundError("initialize the video epoch state before starting the simulator")
    fd = os.open(str(path) + ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        _regular_owned(fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return path, fd


def _read_state(path, port):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        _regular_owned(fd)
        with os.fdopen(fd, "r", encoding="utf-8", closefd=False) as handle:
            text = handle.read(4097)
        if len(text) > 4096:
            raise ValueError("oversized video epoch state")
        row = json.loads(text)
        if (not isinstance(row, dict)
                or set(row) != {"schema", "state_id", "server_port", "reserved_through"}
                or row["schema"] != STATE_SCHEMA or type(row["server_port"]) is not int
                or row["server_port"] != port or type(row["reserved_through"]) is not int
                or not 0 <= row["reserved_through"] <= MAX_EPOCH
                or not isinstance(row["state_id"], str)
                or uuid.UUID(row["state_id"]).hex != row["state_id"]):
            raise ValueError("invalid video epoch state or wrong media port")
        return row
    finally:
        os.close(fd)


def _write_state(path, row):
    """Crash-safe reservation under a separate stable lock inode; startup only."""
    fd, name = tempfile.mkstemp(prefix=path.name + ".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(row, handle, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def initialize_epoch_state(path=DEFAULT_EPOCH_STATE, *, port=8089):
    """Called by the media launcher BEFORE its paired TCP server starts.

    Existing state is validated/reused, never reset. Missing state can only be
    initialized when the local ingress port refuses connections. Do not restore
    an old ledger or change its path while a media server is still running.
    """
    port = _port(port)
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path, lock_fd = _lock_state(path)
    try:
        try:
            row = _read_state(path, port)
        except FileNotFoundError:
            # Only ECONNREFUSED is evidence of a stopped local endpoint. A
            # timeout or unrelated socket error must not initialize/reset it.
            try:
                connection = socket.create_connection(("127.0.0.1", port), timeout=0.25)
            except OSError as exc:
                if exc.errno != errno.ECONNREFUSED:
                    raise RuntimeError("cannot prove paired media server is stopped") from exc
            else:
                connection.close()
                raise RuntimeError("stop the paired media server before initializing missing epoch state")
            row = {"schema": STATE_SCHEMA, "state_id": uuid.uuid4().hex,
                   "server_port": port, "reserved_through": 0}
            _write_state(path, row)
            return {"created": True, **row}
        return {"created": False, **row}
    finally:
        os.close(lock_fd)


class CameraMediaBridge:
    """One simulator publisher per persisted state; latest-only bounded output.

    Each startup reserves 256 epochs atomically and holds a nonblocking flock
    until its worker stops. Thus simulator restart cannot reset the wire epoch
    in a still-live media server. Resets consume epochs in memory, not disk I/O.
    At most 256 distinct scene UUIDs are accepted per bridge instance.
    """

    def __init__(self, epoch_state_path=DEFAULT_EPOCH_STATE, *, port=8089,
                 max_age_s=0.5, _publisher_factory=None, _clock_ns=None):
        self.port = _port(port)
        if type(max_age_s) not in (int, float) or not math.isfinite(max_age_s) or not .05 <= max_age_s <= 2.:
            raise ValueError("media maximum source age must be .05..2 seconds")
        self.max_age_s = float(max_age_s)
        self._clock_ns = _clock_ns or time.monotonic_ns
        self._publisher = None
        self._lock_fd = None
        self._closed = False
        self._scene = None
        self._seen_scenes = set()
        self._sequence = 0
        self._last_capture_ns = None
        self._last_sim_s = None
        self._wire_epoch = None
        self.counts = {key: 0 for key in ("offered_pairs", "submitted_pairs", "invalid_pairs",
                      "stale_pairs", "duplicate_or_regressed_pairs", "publisher_rejected_pairs",
                      "scene_changes", "publish_errors")}
        self.last_error = ""
        self.submit_cost_total_s = self.submit_cost_max_s = 0.
        path, self._lock_fd = _lock_state(epoch_state_path)
        try:
            row = _read_state(path, self.port)
            self._first_epoch = row["reserved_through"] + 1
            if self._first_epoch + EPOCH_BLOCK - 1 > MAX_EPOCH:
                raise ValueError("video epoch capacity exhausted; stop paired server before a new state lifecycle")
            row["reserved_through"] += EPOCH_BLOCK
            _write_state(path, row)
            self.state_id = row["state_id"]
            self._last_reserved_epoch = row["reserved_through"]
            factory = _publisher_factory or load_publisher().LatestFramePublisher
            self._publisher = factory(port=self.port, max_age_s=self.max_age_s)
        except BaseException:
            os.close(self._lock_fd)
            self._lock_fd = None
            raise

    def _reject(self, counter, reason):
        self.counts[counter] += 1
        self.last_error = reason
        return False

    def publish(self, sample):
        """Submit only a fresh pair from RGBOnlyCameraRig.capture(), not a timer.

        Copies stay bounded by the vendor's image limits; encoding and TCP work
        run in its worker. Cost here includes caller-thread RGB copies.
        """
        self.counts["offered_pairs"] += 1
        if self._closed:
            return self._reject("publisher_rejected_pairs", "bridge_closed")
        try:
            scene = sample["scene_epoch"]
            sequence = sample["pair_sequence"]
            captured_s = sample["acquired_wall_monotonic_s"]
            sim_s = sample["sim_time_s"]
            frames = sample["frames"]
            if (not isinstance(scene, str) or uuid.UUID(scene).hex != scene
                    or type(sequence) is not int or not 1 <= sequence <= MAX_SEQUENCE
                    or type(captured_s) not in (float, int) or not math.isfinite(captured_s)
                    or captured_s <= 0 or type(sim_s) not in (float, int)
                    or not math.isfinite(sim_s) or sim_s < 0
                    or set(frames) != {"D405", "D455"}):
                raise ValueError("invalid RGB pair identity or timestamps")
            for frame in frames.values():
                if (str(frame.dtype) != "uint8" or len(frame.shape) != 3 or frame.shape[2] != 3
                        or not 1 <= frame.shape[0] <= 1080 or not 1 <= frame.shape[1] <= 1920):
                    raise ValueError("RGB pair requires bounded HxWx3 uint8 images")
            captured_ns = int(captured_s * 1_000_000_000)
            if not 1 <= captured_ns <= 2**63 - 1:
                raise ValueError("capture time outside media wire range")
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return self._reject("invalid_pairs", "invalid_rgb_pair")
        age_ns = self._clock_ns() - captured_ns
        if age_ns < 0 or age_ns > self.max_age_s * 1e9:
            return self._reject("stale_pairs", "capture_time_stale_or_future")
        new_scene = scene != self._scene
        if ((self._last_capture_ns is not None and captured_ns <= self._last_capture_ns)
                or (new_scene and scene in self._seen_scenes)
                or (not new_scene and (sequence <= self._sequence or sim_s <= self._last_sim_s))):
            return self._reject("duplicate_or_regressed_pairs", "cached_or_regressed_rgb_pair")
        if new_scene and len(self._seen_scenes) >= EPOCH_BLOCK:
            return self._reject("invalid_pairs", "scene_epoch_block_exhausted_restart_publisher")
        epoch = self._first_epoch + len(self._seen_scenes) if new_scene else self._wire_epoch
        started = time.perf_counter()
        try:
            accepted = self._publisher.publish(frames["D455"], frames["D405"], sequence=sequence,
                        scene_epoch=epoch, sim_time_s=sim_s, capture_monotonic_ns=captured_ns)
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            return self._reject("publish_errors", "publisher_" + type(exc).__name__)
        finally:
            cost = time.perf_counter() - started
            self.submit_cost_total_s += cost
            self.submit_cost_max_s = max(self.submit_cost_max_s, cost)
        if not accepted:
            return self._reject("publisher_rejected_pairs", "publisher_rejected")
        if new_scene:
            self._seen_scenes.add(scene)
            self.counts["scene_changes"] += 1
        self._scene, self._wire_epoch = scene, epoch
        self._sequence, self._last_capture_ns, self._last_sim_s = sequence, captured_ns, sim_s
        self.counts["submitted_pairs"] += 1
        self.last_error = ""
        return True

    def summary(self):
        publisher = self._publisher
        return {"schema": "chopsticks.sim_video_bridge_summary.v1", "enabled": True,
                "delivery_version": "0.2.3",
                "transport": "TCP_LOOPBACK_ONLY", "target": ["127.0.0.1", self.port],
                "layout": "D455_OVERVIEW_LEFT_D405_WRIST_RIGHT", "counts": dict(self.counts),
                "state_id": self.state_id, "scene_uuid": self._scene, "wire_scene_epoch": self._wire_epoch,
                "reserved_epoch_first": self._first_epoch, "reserved_epoch_last": self._last_reserved_epoch,
                "last_pair_sequence": self._sequence, "last_capture_monotonic_ns": self._last_capture_ns,
                "publisher_sent": getattr(publisher, "sent", 0),
                "publisher_pending_replaced": getattr(publisher, "replaced", 0),
                "publisher_dropped": getattr(publisher, "dropped", 0),
                "publisher_last_error": getattr(publisher, "last_error", ""), "last_error": self.last_error,
                "closed": self._closed, "pending_capacity": 1, "inflight_capacity": 1,
                "max_source_age_s": self.max_age_s,
                "submit_caller_cost_total_s": self.submit_cost_total_s,
                "submit_caller_cost_max_s": self.submit_cost_max_s,
                "headset_decode_verified": False, "video_control_interlock": False,
                "render_reference_time_verified": False, "pixel_recording": False,
                "capture_timestamp_origin": "ORIGINAL_ISAACLAB_PAIR_ACQUIRED_HOST_MONOTONIC"}

    def close(self):
        self._closed = True
        if self._publisher is not None:
            self._publisher.close()
            thread = getattr(self._publisher, "_thread", None)
            if thread is not None and thread.is_alive():
                raise RuntimeError("media worker did not stop; epoch ownership retained, retry close")
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
