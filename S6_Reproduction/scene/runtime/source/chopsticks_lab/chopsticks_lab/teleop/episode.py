"""Bounded, fail-closed multi-rate episode recording; no device/network/Isaac API.

RGB uint8 and depth float32 are independent lossless NPY arrays (never pickle).
An atomically published manifest establishes completeness, not task success or
hardware safety. The writer owns a newly created directory and one disk thread.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import queue
import re
import threading
import time

SCHEMA = "chopsticks.teleop_episode.v1"
MAX_JSON_BYTES = 1_048_576
MAX_MANIFEST_BYTES = 32_000_000
DEFAULT_MAX_BYTES = 2_000_000_000
EVENTS = frozenset({"start", "stop", "arm", "pause", "reanchor", "fault",
                    "recordpause", "recordresume", "status"})
_CAMERA_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


class EpisodeError(ValueError):
    pass


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EpisodeError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise EpisodeError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise EpisodeError(f"{label} must be finite")
    return result


def _integer(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= 2**53 - 1:
        raise EpisodeError(f"{label} must be integer >= {minimum}")
    return value


def _tree(value):
    if value is None or type(value) in (str, bool):
        return
    if type(value) in (float, int):
        _number(value, "JSON number")
    elif isinstance(value, list):
        for item in value:
            _tree(item)
    elif isinstance(value, dict):
        if any(type(key) is not str for key in value):
            raise EpisodeError("JSON keys must be strings")
        for item in value.values():
            _tree(item)
    else:
        raise EpisodeError(f"unsupported JSON type {type(value).__name__}")


def _json_bytes(value, limit=MAX_JSON_BYTES):
    try:
        _tree(value)
    except (ValueError, TypeError, RecursionError) as exc:
        raise EpisodeError(f"invalid finite JSON: {exc}") from exc
    return _encoded_json(value, limit)


def _encoded_json(value, limit=MAX_JSON_BYTES):
    """Encode an already tree-validated private copy; still forbid NaN/oversize."""
    try:
        raw = (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise EpisodeError(f"invalid finite JSON: {exc}") from exc
    if len(raw) > limit:
        raise EpisodeError("JSON exceeds byte limit")
    return raw


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise EpisodeError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def _parse(raw):
    try:
        value = json.loads(raw, object_pairs_hook=_pairs)
        _tree(value)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise EpisodeError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise EpisodeError("JSON record must be an object")
    return value


def _copy_json(value):
    if not isinstance(value, dict):
        raise EpisodeError("record must be a dictionary")
    # The encoder has just checked every source value and generated valid JSON.
    # Do not traverse the resulting private copy a second time; untrusted files
    # still always go through _parse and its full strict validation.
    return json.loads(_json_bytes(value))


def _times(record, *, camera=False):
    step = _integer(record.get("sim_step"), "sim_step")
    sim = _number(record.get("sim_time_s"), "sim_time_s")
    wall_key = "receipt_monotonic_s" if camera else "wall_monotonic_s"
    wall = _number(record.get(wall_key), wall_key)
    if sim < 0 or wall < 0:
        raise EpisodeError("timestamps must be nonnegative")
    return step, sim, wall


def _vector(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise EpisodeError(f"{label} requires {length} values")
    return [_number(item, label) for item in value]


def _state(record):
    _times(record)
    names = record.get("joint_names")
    if not isinstance(names, list) or not 1 <= len(names) <= 256 or any(
            not isinstance(name, str) or not name or len(name) > 128 for name in names):
        raise EpisodeError("joint_names requires 1..256 nonempty strings")
    if len(set(names)) != len(names):
        raise EpisodeError("duplicate joint names")
    _vector(record.get("q_actual"), len(names), "q_actual")
    _vector(record.get("q_cmd"), len(names), "q_cmd")
    if "q_velocity" in record:
        _vector(record["q_velocity"], len(names), "q_velocity")
    if type(record.get("armed")) is not bool or not isinstance(record.get("reason"), str):
        raise EpisodeError("state requires boolean armed and string reason")


def _event(record):
    _times(record)
    if not isinstance(record.get("event"), str) or record["event"] not in EVENTS:
        raise EpisodeError("unknown event type")
    if "payload" in record and not isinstance(record["payload"], dict):
        raise EpisodeError("event payload must be an object")


def _camera_meta(record):
    _times(record, camera=True)
    _integer(record.get("frame_index"), "frame_index")
    matrix = record.get("K")
    if not isinstance(matrix, list) or len(matrix) != 3:
        raise EpisodeError("K requires a 3x3 matrix")
    matrix = [_vector(row, 3, "K row") for row in matrix]
    if matrix[0][0] <= 0 or matrix[1][1] <= 0 or matrix[2] != [0., 0., 1.]:
        raise EpisodeError("invalid pinhole K")
    pose = _vector(record.get("pose_w"), 7, "pose_w xyz+wxyz")
    if abs(sum(value*value for value in pose[3:]) - 1.) > .002:
        raise EpisodeError("camera pose quaternion must be unit wxyz")
    if record.get("pose_convention") != "ros_optical_z_forward_y_down":
        raise EpisodeError("camera pose_convention must name the ROS optical frame")
    if not isinstance(record.get("intrinsic_status"), str) or not record["intrinsic_status"]:
        raise EpisodeError("intrinsic_status is required")
    if record.get("capture_modality") == "rgb":
        if any(key.startswith("depth_") for key in record):
            raise EpisodeError("RGB-only record must not claim depth data")
        return
    if record.get("capture_modality", "rgbd") != "rgbd":
        raise EpisodeError("unknown camera capture modality")
    if record.get("depth_units") != "m":
        raise EpisodeError("depth_units must be m")
    if record.get("depth_type") != "distance_to_image_plane":
        raise EpisodeError("depth_type must explicitly be distance_to_image_plane")


def _metadata(record):
    if not isinstance(record, dict) or record.get("data_origin") not in ("synthetic", "simulation", "hardware", "mixed"):
        raise EpisodeError("invalid data_origin")
    for key in ("real_tracker_verified", "real_glove_verified", "task_success_verified"):
        if type(record.get(key)) is not bool:
            raise EpisodeError(f"{key} must be explicitly boolean")
    # A synthetic source cannot prove a real input device, even if its renderer
    # or retarget implementation is the real SDK.
    if record["data_origin"] in ("synthetic", "simulation") and (
            record["real_tracker_verified"] or record["real_glove_verified"]):
        raise EpisodeError("synthetic/simulation origin cannot verify real input devices")


def _hash(path):
    before = path.stat()
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            total += len(chunk)
            if total > before.st_size:
                raise EpisodeError("file grew during hash verification")
            digest.update(chunk)
    after = path.stat()
    if total != before.st_size or (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns):
        raise EpisodeError("file changed during hash verification")
    return digest.hexdigest()


class EpisodeWriter:
    """Single-producer recording API with bounded asynchronous disk writes.

    Every append copies its payload before returning; rejected/overflowed jobs
    poison the whole episode. After failure, close publishes status=failed but
    never claims completeness. No automatic drop, compression loss or overwrite.
    """

    def __init__(self, root, metadata=None, *, max_queue_items=64,
                 max_queue_bytes=128*1024*1024, max_total_bytes=DEFAULT_MAX_BYTES,
                 max_records=100000, max_frame_pixels=4_194_304, close_timeout_s=30.):
        for value, label in ((max_queue_items, "max_queue_items"), (max_queue_bytes, "max_queue_bytes"),
                             (max_total_bytes, "max_total_bytes"), (max_records, "max_records"),
                             (max_frame_pixels, "max_frame_pixels")):
            _integer(value, label, 1)
        if not 0 < _number(close_timeout_s, "close_timeout_s") <= 60:
            raise EpisodeError("close_timeout_s must be in (0,60]")
        defaults = dict(data_origin="simulation", real_tracker_verified=False,
                        real_glove_verified=False, task_success_verified=False)
        defaults.update(metadata or {})
        self.metadata = _copy_json(defaults)
        _metadata(self.metadata)
        self.root = Path(root).absolute()
        self._creation_directories = {self.root, self.root.parent}
        new_parent = self.root.parent
        while not new_parent.exists():
            self._creation_directories.update((new_parent, new_parent.parent))
            new_parent = new_parent.parent
        self.root.mkdir(parents=True, exist_ok=False)
        self.max_queue_bytes, self.max_total_bytes = max_queue_bytes, max_total_bytes
        self.max_records, self.max_frame_pixels = max_records, max_frame_pixels
        self.close_timeout_s = close_timeout_s
        self._queue = queue.Queue(maxsize=max_queue_items)
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._failure = None
        self._closed = False
        self._manifest = None
        self._pending_bytes = 0
        self._pending_jobs = 0
        self._reserved_bytes = 0
        self._accepted = self._written = 0
        self._stream_counts = {}
        self._times = {}
        self._joint_names = None
        self._paths = {"episode_start.json"}
        self._handles = {}
        start = _json_bytes(dict(schema=SCHEMA, metadata=self.metadata,
                                created_wall_time_s=time.time(), state="in_progress"))
        if len(start) > max_total_bytes:
            raise EpisodeError("episode header exceeds total byte budget")
        self._reserved_bytes = len(start)
        with (self.root / "episode_start.json").open("xb") as stream:
            stream.write(start)
            stream.flush()
            os.fsync(stream.fileno())
        self._thread = threading.Thread(target=self._work, name="teleop-episode-writer", daemon=True)
        self._thread.start()

    @property
    def failure(self):
        with self._condition:
            return self._failure

    def _poison(self, reason):
        with self._condition:
            if self._failure is None:
                self._failure = str(reason)[:2000]
            self._condition.notify_all()

    def check_health(self):
        with self._condition:
            if self._failure:
                raise EpisodeError(self._failure)
            if self._closed:
                raise EpisodeError("episode is closed")

    def _submit(self, stream, record, arrays=None):
        self.check_health()
        if "record_index" in record:
            raise EpisodeError("record_index is reserved for the episode writer")
        size = len(_encoded_json(record)) + 1024
        if arrays is not None:
            size += sum(array.nbytes for array in arrays) + 1024
        with self._condition:
            self.check_health()
            if self._accepted >= self.max_records or self._reserved_bytes + size > self.max_total_bytes:
                raise EpisodeError("episode record/total-byte budget exhausted")
            if self._pending_bytes + size > self.max_queue_bytes:
                raise EpisodeError("episode queue byte budget exhausted")
            camera = stream.startswith("camera/")
            current = _times(record, camera=camera)
            previous = self._times.get(stream)
            if previous is not None:
                if stream == "events":
                    bad = any(a < b for a, b in zip(current, previous))
                else:
                    bad = current[0] <= previous[0] or current[1] <= previous[1] or current[2] < previous[2]
                if bad:
                    raise EpisodeError(f"{stream} timeline regressed or repeated")
            if camera and previous is not None and record["frame_index"] <= self._times[stream+"/frame"]:
                raise EpisodeError("camera frame_index must increase")
            if stream == "states":
                if self._joint_names is not None and record["joint_names"] != self._joint_names:
                    raise EpisodeError("joint order changed within episode")
                self._joint_names = record["joint_names"]
            record["record_index"] = self._accepted
            try:
                self._queue.put_nowait((stream, record, arrays, size))
            except queue.Full as exc:
                raise EpisodeError("episode queue item budget exhausted") from exc
            self._times[stream] = current
            if camera:
                self._times[stream+"/frame"] = record["frame_index"]
            self._accepted += 1
            self._reserved_bytes += size
            self._pending_bytes += size
            self._pending_jobs += 1
            return record["record_index"]

    def append_state(self, record):
        try:
            data = _copy_json(record)
            _state(data)
            return self._submit("states", data)
        except Exception as exc:
            self._poison(exc)
            raise EpisodeError(str(exc)) from exc

    def append_event(self, record):
        try:
            data = _copy_json(record)
            _event(data)
            return self._submit("events", data)
        except Exception as exc:
            self._poison(exc)
            raise EpisodeError(str(exc)) from exc

    def append_camera(self, camera_name, rgb, depth, metadata):
        try:
            import numpy as np
            if not isinstance(camera_name, str) or not _CAMERA_NAME.fullmatch(camera_name):
                raise EpisodeError("unsafe camera name")
            data = _copy_json(metadata)
            if data.get("capture_modality", "rgbd") != "rgbd":
                raise EpisodeError("append_camera is RGB-D; use append_rgb for RGB only")
            _camera_meta(data)
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise EpisodeError("RGB must be uint8 HxWx3")
            if not isinstance(depth, np.ndarray) or depth.dtype != np.float32 or depth.shape != rgb.shape[:2]:
                raise EpisodeError("depth must be float32 HxW matching RGB")
            if not 0 < depth.size <= self.max_frame_pixels:
                raise EpisodeError("camera frame pixel limit exceeded")
            if "record_index" in data or "rgb_path" in data or "depth_path" in data:
                raise EpisodeError("camera reserved output fields supplied")
            data.update(camera_name=camera_name, image_shape=list(rgb.shape),
                        depth_shape=list(depth.shape), rgb_dtype="uint8", depth_dtype="float32",
                        depth_invalid_pixels=int((~np.isfinite(depth) | (depth <= 0)).sum()),
                        depth_nonfinite_pixels=int((~np.isfinite(depth)).sum()))
            arrays = (np.array(rgb, copy=True, order="C"), np.array(depth, copy=True, order="C"))
            return self._submit("camera/" + camera_name, data, arrays)
        except Exception as exc:
            self._poison(exc)
            raise EpisodeError(str(exc)) from exc

    def append_rgb(self, camera_name, rgb, metadata):
        """Lossless RGB-only stream using the same bounded asynchronous writer.

        No depth is fabricated. Caller buffers are copied before return; all
        times identify simulation/acquisition, not a real sensor exposure.
        """
        try:
            import numpy as np
            if not isinstance(camera_name, str) or not _CAMERA_NAME.fullmatch(camera_name):
                raise EpisodeError("unsafe camera name")
            data = _copy_json(metadata)
            if data.get("capture_modality") != "rgb":
                raise EpisodeError("append_rgb requires capture_modality=rgb")
            _camera_meta(data)
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise EpisodeError("RGB must be uint8 HxWx3")
            if not 0 < rgb.shape[0]*rgb.shape[1] <= self.max_frame_pixels:
                raise EpisodeError("camera frame pixel limit exceeded")
            if "record_index" in data or "rgb_path" in data:
                raise EpisodeError("camera reserved output fields supplied")
            data.update(camera_name=camera_name, image_shape=list(rgb.shape), rgb_dtype="uint8")
            return self._submit("camera/"+camera_name, data, (np.array(rgb, copy=True, order="C"),))
        except Exception as exc:
            self._poison(exc)
            raise EpisodeError(str(exc)) from exc

    def _write_job(self, stream, record, arrays):
        if arrays is not None:
            import numpy as np
            directory = self.root / stream
            directory.mkdir(parents=True, exist_ok=True)
            stem = f"{record['frame_index']:010d}"
            for key, array in zip(("rgb", "depth"), arrays):
                relative = f"{stream}/{stem}.{key}.npy"
                with (self.root / relative).open("xb") as output:
                    np.save(output, array, allow_pickle=False)
                self._paths.add(relative)
                record[key + "_path"] = relative
        relative = stream + ("/frames.jsonl" if arrays is not None else ".jsonl")
        if relative not in self._handles:
            self._handles[relative] = (self.root / relative).open("xb")
            self._paths.add(relative)
        # All caller-owned values were validated and copied before queuing;
        # only generated integer/string output fields have since been added.
        self._handles[relative].write(_encoded_json(record))

    def _work(self):
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    stream, record, arrays, size = self._queue.get(timeout=.05)
                except queue.Empty:
                    continue
                try:
                    if not self.failure:
                        self._write_job(stream, record, arrays)
                        self._written += 1
                        self._stream_counts[stream] = self._stream_counts.get(stream, 0) + 1
                except BaseException as exc:
                    self._poison(f"disk writer failed: {type(exc).__name__}: {exc}")
                finally:
                    with self._condition:
                        self._pending_jobs -= 1
                        self._pending_bytes -= size
                        self._condition.notify_all()
                    self._queue.task_done()
        finally:
            for handle in self._handles.values():
                try:
                    handle.flush()
                    os.fsync(handle.fileno())
                except BaseException as exc:
                    self._poison(f"disk close failed: {type(exc).__name__}: {exc}")
                finally:
                    try:
                        handle.close()
                    except BaseException as exc:
                        self._poison(f"disk handle close failed: {type(exc).__name__}: {exc}")
            # np.save's context manager closes the arrays, but close alone does
            # NOT make their data durable. Keep this potentially slow barrier
            # inside the worker so close_timeout_s also bounds this final phase.
            for relative in sorted(self._paths):
                if relative.endswith(".npy"):
                    try:
                        with (self.root / relative).open("rb") as array_file:
                            os.fsync(array_file.fileno())
                    except BaseException as exc:
                        self._poison(f"array durability barrier failed: {type(exc).__name__}: {exc}")
            directories = set(self._creation_directories)
            for relative in self._paths:
                parent = (self.root / relative).parent
                while parent != self.root:
                    directories.add(parent)
                    parent = parent.parent
            for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
                try:
                    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
                except BaseException as exc:
                    self._poison(f"directory durability barrier failed: {type(exc).__name__}: {exc}")

    def flush(self, timeout_s=None):
        """Wait for queued writes. Durability fsync occurs at close, not per frame."""
        timeout_s = self.close_timeout_s if timeout_s is None else _number(timeout_s, "timeout_s")
        if not 0 < timeout_s <= 60:
            raise EpisodeError("flush timeout_s must be in (0,60]")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while self._pending_jobs:
                self.check_health()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._poison("episode flush timed out")
                    raise EpisodeError(self._failure)
                self._condition.wait(min(remaining, .1))
            self.check_health()

    def close(self, status="complete", summary=None):
        if status not in ("complete", "failed", "aborted"):
            raise EpisodeError("status must be complete, failed or aborted")
        if self._manifest is not None:
            return self._manifest
        try:
            summary = _copy_json(summary or {})
        except EpisodeError as exc:
            self._poison(f"invalid closing summary: {exc}")
            summary = {"closing_summary_rejected": True}
        self._closed = True
        self._stop.set()
        self._thread.join(self.close_timeout_s)
        if self._thread.is_alive():
            self._poison("episode disk worker close timed out; no final manifest published")
            raise EpisodeError(self._failure)
        if self.failure:
            status = "failed"
        files = []
        for relative in sorted(self._paths):
            path = self.root / relative
            files.append(dict(path=relative, size_bytes=path.stat().st_size, sha256=_hash(path)))
        manifest = dict(schema=SCHEMA, status=status, metadata=self.metadata, summary=summary,
                        accepted_records=self._accepted, written_records=self._written,
                        streams=self._stream_counts, files=files, error=self.failure,
                        data_integrity_only=True, hardware_safety_verified=False)
        if status == "complete" and (self._written != self._accepted or not self._stream_counts.get("states")):
            manifest.update(status="failed", error="complete episode requires all accepted writes and >=1 state")
        pending = self.root / "manifest.pending.json"
        raw = _json_bytes(manifest, MAX_MANIFEST_BYTES)
        if sum(item["size_bytes"] for item in files) + len(raw) > self.max_total_bytes:
            self._poison("final manifest exceeds episode byte budget; no manifest published")
            raise EpisodeError(self._failure)
        with pending.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Same-filesystem link is atomic and refuses to replace any destination.
        os.link(pending, self.root / "manifest.json")
        pending.unlink()
        directory_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        self._manifest = manifest
        return manifest

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        manifest = self.close("aborted" if exc_type else "complete")
        if exc_type is None and manifest["status"] != "complete":
            raise EpisodeError(manifest.get("error") or manifest["status"])


def _safe_path(root, relative):
    if not isinstance(relative, str):
        raise EpisodeError("manifest path must be a string")
    parsed = PurePosixPath(relative)
    if not relative or parsed.is_absolute() or any(part in ("..", ".", "") for part in relative.split("/")) or "\\" in relative:
        raise EpisodeError("unsafe manifest path")
    path = root
    for part in parsed.parts:
        path /= part
        if path.is_symlink():
            raise EpisodeError("symlinks are not episode evidence")
    if not path.is_file():
        raise EpisodeError(f"missing episode file {relative}")
    return path


def _rows(path, *, max_records):
    with path.open("rb") as stream:
        for count in range(max_records+1):
            raw = stream.readline(MAX_JSON_BYTES+1)
            if not raw:
                return
            if count >= max_records or len(raw) > MAX_JSON_BYTES or not raw.endswith(b"\n"):
                raise EpisodeError("record count/line bound or truncated JSONL")
            yield _parse(raw)


def iter_episode_records(root, stream="states", *, max_records=100000):
    """Read data only, preserving times; validate_episode must precede replay."""
    _integer(max_records, "max_records", 1)
    root = Path(root).absolute()
    if stream in ("states", "events"):
        relative = stream + ".jsonl"
    elif stream.startswith("camera/") and _CAMERA_NAME.fullmatch(stream[7:]):
        relative = stream + "/frames.jsonl"
    else:
        raise EpisodeError("invalid stream name")
    yield from _rows(_safe_path(root, relative), max_records=max_records)


def validate_episode(root, *, require_complete=True, expected_cameras=(),
                     max_total_bytes=DEFAULT_MAX_BYTES, max_records=100000):
    """Check hashes, lossless array structure, timelines and exact file inventory.

    Validation checks self-consistency, NOT external signature authenticity,
    actual camera calibration, human task success, or hardware safety.
    """
    _integer(max_records, "max_records", 1)
    _integer(max_total_bytes, "max_total_bytes", 1)
    root = Path(root).absolute()
    if root.is_symlink() or not root.is_dir():
        raise EpisodeError("episode root must be a real directory")
    manifest_path = _safe_path(root, "manifest.json")
    if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
        raise EpisodeError("manifest byte limit")
    manifest = _parse(manifest_path.read_bytes())
    if manifest.get("schema") != SCHEMA or manifest.get("status") not in ("complete", "failed", "aborted"):
        raise EpisodeError("invalid episode manifest schema/status")
    if require_complete and manifest["status"] != "complete":
        raise EpisodeError(f"episode is {manifest['status']}, not complete")
    if manifest.get("data_integrity_only") is not True or manifest.get("hardware_safety_verified") is not False:
        raise EpisodeError("episode must explicitly exclude hardware safety acceptance")
    _integer(manifest.get("accepted_records"), "accepted_records")
    _integer(manifest.get("written_records"), "written_records")
    if manifest_path.stat().st_size > max_total_bytes:
        raise EpisodeError("manifest exceeds total-byte budget")
    _metadata(manifest.get("metadata", {}))
    files = manifest.get("files")
    if not isinstance(files, list) or len(files) > max_records*3+3:
        raise EpisodeError("invalid/bounded manifest file inventory")
    paths, total = {}, manifest_path.stat().st_size
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "size_bytes", "sha256"}:
            raise EpisodeError("invalid manifest file entry")
        relative = item["path"]
        if not isinstance(relative, str):
            raise EpisodeError("manifest path must be a string")
        if relative in paths or relative in ("manifest.json", "manifest.pending.json"):
            raise EpisodeError("duplicate or reserved manifest inventory path")
        path = _safe_path(root, relative)
        size = _integer(item["size_bytes"], "size_bytes")
        total += size
        if total > max_total_bytes or path.stat().st_size != size:
            raise EpisodeError("episode file size/budget mismatch")
        if not isinstance(item["sha256"], str) or len(item["sha256"]) != 64 or _hash(path) != item["sha256"]:
            raise EpisodeError(f"SHA256 mismatch: {relative}")
        paths[relative] = path
    actual_files = set()
    for entry_count, path in enumerate(root.rglob("*"), 1):
        if path.is_symlink():
            raise EpisodeError("episode contains a symlink")
        if path.is_file():
            actual_files.add(path.relative_to(root).as_posix())
        if entry_count > max_records*4+8:
            raise EpisodeError("episode filesystem inventory exceeds bound")
    if actual_files != set(paths) | {"manifest.json"}:
        raise EpisodeError("unlisted or missing files in episode")
    if "episode_start.json" not in paths or paths["episode_start.json"].stat().st_size > MAX_JSON_BYTES:
        raise EpisodeError("missing/bounded episode start metadata")
    start = _parse(paths["episode_start.json"].read_bytes())
    if start.get("schema") != SCHEMA or start.get("metadata") != manifest["metadata"]:
        raise EpisodeError("episode metadata changed")
    streams = manifest.get("streams")
    if not isinstance(streams, dict):
        raise EpisodeError("invalid stream inventory")
    record_indices, referenced, joint_names = set(), {"episode_start.json"}, None
    counted, camera_counts, rates = 0, {}, {}
    for name, expected_count in streams.items():
        _integer(expected_count, "stream count", 1)
        if expected_count > max_records:
            raise EpisodeError("stream record limit")
        previous = last_frame = first_times = None
        rows = 0
        if name in ("states", "events"):
            relative = name + ".jsonl"
        elif name.startswith("camera/") and _CAMERA_NAME.fullmatch(name[7:]):
            relative = name + "/frames.jsonl"
        else:
            raise EpisodeError("unknown manifest stream")
        if relative not in paths:
            raise EpisodeError("stream JSONL not in manifest")
        referenced.add(relative)
        for record in _rows(paths[relative], max_records=max_records):
            index = _integer(record.get("record_index"), "record_index")
            if index in record_indices:
                raise EpisodeError("duplicate global record index")
            record_indices.add(index)
            is_camera = name.startswith("camera/")
            current = _times(record, camera=is_camera)
            if first_times is None:
                first_times = current
            if previous is not None and ((name == "events" and any(a < b for a, b in zip(current, previous))) or
                    (name != "events" and (current[0] <= previous[0] or current[1] <= previous[1] or current[2] < previous[2]))):
                raise EpisodeError("stream timeline not monotonic")
            previous = current
            if name == "states":
                _state(record)
                if joint_names is not None and joint_names != record["joint_names"]:
                    raise EpisodeError("recorded joint order changed")
                joint_names = record["joint_names"]
            elif name == "events":
                _event(record)
            else:
                _camera_meta(record)
                rgb_only = record.get("capture_modality") == "rgb"
                if record.get("rgb_dtype") != "uint8" or (not rgb_only and record.get("depth_dtype") != "float32"):
                    raise EpisodeError("camera dtype metadata mismatch")
                if not rgb_only:
                    _integer(record.get("depth_invalid_pixels"), "depth_invalid_pixels")
                    _integer(record.get("depth_nonfinite_pixels"), "depth_nonfinite_pixels")
                if record.get("camera_name") != name[7:] or (last_frame is not None and record["frame_index"] <= last_frame):
                    raise EpisodeError("camera name/frame sequence mismatch")
                last_frame = record["frame_index"]
                import numpy as np
                shapes = []
                arrays = (("rgb", "uint8", 3),) if rgb_only else (("rgb", "uint8", 3), ("depth", "float32", 2))
                for key, dtype, dims in arrays:
                    array_path = record.get(key+"_path")
                    expected_path = f"{name}/{last_frame:010d}.{key}.npy"
                    if array_path != expected_path or array_path not in paths or array_path in referenced:
                        raise EpisodeError("camera array reference mismatch")
                    referenced.add(array_path)
                    try:
                        array = np.load(paths[array_path], allow_pickle=False, mmap_mode="r", max_header_size=10000)
                    except (ValueError, OSError, EOFError) as exc:
                        raise EpisodeError(f"invalid lossless array: {exc}") from exc
                    if not isinstance(array, np.ndarray) or array.dtype != np.dtype(dtype) or array.ndim != dims:
                        raise EpisodeError("camera dtype/dimensions mismatch")
                    if not 0 < array.size <= 4_194_304 * (3 if key == "rgb" else 1):
                        raise EpisodeError("camera array element budget")
                    if array.offset + array.nbytes != paths[array_path].stat().st_size:
                        raise EpisodeError("lossless array has trailing or truncated data")
                    shapes.append(list(array.shape))
                    if key == "depth":
                        if record.get("depth_invalid_pixels") != int((~np.isfinite(array) | (array <= 0)).sum()) or record.get("depth_nonfinite_pixels") != int((~np.isfinite(array)).sum()):
                            raise EpisodeError("depth invalid-pixel counts mismatch")
                    del array
                if (shapes[0] != record.get("image_shape") or shapes[0][-1] != 3
                        or (not rgb_only and (shapes[1] != record.get("depth_shape") or shapes[0] != shapes[1]+[3]))):
                    raise EpisodeError("RGB/depth metadata dimensions mismatch")
                camera_counts[name[7:]] = camera_counts.get(name[7:], 0)+1
            rows += 1
            counted += 1
            if counted > max_records:
                raise EpisodeError("episode record limit")
        if rows != expected_count:
            raise EpisodeError("stream count mismatch")
        sim_elapsed, wall_elapsed = previous[1]-first_times[1], previous[2]-first_times[2]
        rates[name] = dict(records=rows, sim_span_s=sim_elapsed, receipt_span_s=wall_elapsed,
                           mean_records_per_sim_second=(rows-1)/sim_elapsed if sim_elapsed > 0 else None,
                           mean_records_per_receipt_second=(rows-1)/wall_elapsed if wall_elapsed > 0 else None,
                           rate_scope="RECORDED_STREAM_NOT_HARDWARE_SENSOR_RATE")
    if referenced != set(paths):
        raise EpisodeError("unreferenced files in manifest")
    if counted != manifest.get("written_records") or record_indices != set(range(counted)):
        raise EpisodeError("missing records or index continuity mismatch")
    if manifest["status"] == "complete" and (counted != manifest.get("accepted_records") or not streams.get("states") or manifest.get("error") is not None):
        raise EpisodeError("complete manifest contains failure/incomplete data")
    if any(name not in camera_counts for name in expected_cameras):
        raise EpisodeError("required camera stream missing")
    return dict(status="EPISODE_INTEGRITY_PASS", episode_status=manifest["status"], records=counted,
                cameras=camera_counts, streams=rates, bytes_verified=total, files_verified=len(paths),
                metadata=manifest["metadata"], scope="OFFLINE_DATA_INTEGRITY_NOT_TASK_OR_HARDWARE_ACCEPTANCE",
                hardware_safety_verified=False)


def audit_camera_rig(root, *, require_d405_motion=False, max_records=100000,
                     max_total_bytes=DEFAULT_MAX_BYTES):
    """Independent offline reported-pose/image checks after full integrity audit.

    Constancy of D405-to-TCP verifies the *recorded* rigid camera chain, not real
    hand-eye calibration or agreement of the renderer's hidden camera extrinsic.
    """
    import numpy as np
    from .mapping import quat_inverse, quat_multiply, quat_rotate, quaternion_angle

    validate_episode(root, expected_cameras=("D405", "CentralCamera"), max_records=max_records,
                     max_total_bytes=max_total_bytes)
    root = Path(root)
    tcp_by_step = {}
    for record in iter_episode_records(root, max_records=max_records):
        pose = _vector(record.get("tcp_pose_w_wxyz"), 7, "tcp_pose_w_wxyz")
        if abs(sum(value*value for value in pose[3:])-1.) > .002:
            raise EpisodeError("TCP quaternion is not unit")
        tcp_by_step[record["sim_step"]] = pose
    result = {}
    for name in ("D405", "CentralCamera"):
        first_pose = first_relative = first_k = None
        absolute_position = absolute_angle = relative_position = relative_angle = 0.
        rgb_hashes = set()
        valid_ratios, rgb_stds = [], []
        count = 0
        for record in iter_episode_records(root, "camera/"+name, max_records=max_records):
            pose = record["pose_w"]
            q = (*pose[4:7], pose[3])
            if first_pose is None:
                first_pose, first_k = pose, record["K"]
            if record["K"] != first_k:
                raise EpisodeError(f"{name} intrinsics changed during episode")
            absolute_position = max(absolute_position, math.dist(pose[:3], first_pose[:3]))
            absolute_angle = max(absolute_angle, quaternion_angle(q, (*first_pose[4:7], first_pose[3])))
            if name == "D405":
                tcp = tcp_by_step.get(record["sim_step"])
                if tcp is None:
                    raise EpisodeError("D405 frame has no same-step TCP state")
                inverse_tcp = quat_inverse((*tcp[4:7], tcp[3]))
                rel_position = quat_rotate(inverse_tcp, tuple(a-b for a, b in zip(pose[:3], tcp[:3])))
                rel_q = quat_multiply(inverse_tcp, q)
                if first_relative is None:
                    first_relative = rel_position, rel_q
                relative_position = max(relative_position, math.dist(rel_position, first_relative[0]))
                relative_angle = max(relative_angle, quaternion_angle(rel_q, first_relative[1]))
            rgb_path = _safe_path(root, record["rgb_path"])
            depth_path = _safe_path(root, record["depth_path"])
            rgb = np.load(rgb_path, allow_pickle=False, mmap_mode="r")
            depth = np.load(depth_path, allow_pickle=False, mmap_mode="r")
            rgb_hashes.add(_hash(rgb_path))
            rgb_stds.append(float(rgb.std()))
            valid_ratios.append(float((np.isfinite(depth) & (depth > 0.)).mean()))
            del rgb, depth
            count += 1
        if min(valid_ratios) <= 0 or min(rgb_stds) <= 0:
            raise EpisodeError(f"{name} has empty depth or constant RGB")
        if name == "CentralCamera" and (absolute_position > 1e-6 or absolute_angle > .002):
            raise EpisodeError("CentralCamera reported world pose is not fixed")
        if name == "D405" and (relative_position > 1e-4 or relative_angle > .002):
            raise EpisodeError("D405 reported TCP-relative transform is not rigid")
        if name == "D405" and require_d405_motion and absolute_position <= 1e-6 and absolute_angle <= .002:
            raise EpisodeError("D405 reported pose never moved")
        result[name] = dict(frames=count, unique_rgb_arrays=len(rgb_hashes),
                            rgb_std_min=min(rgb_stds), depth_valid_ratio_min=min(valid_ratios),
                            depth_valid_ratio_max=max(valid_ratios),
                            world_translation_from_first_max_m=absolute_position,
                            world_rotation_from_first_max_rad=absolute_angle,
                            tcp_relative_translation_drift_m=relative_position if name == "D405" else None,
                            tcp_relative_rotation_drift_rad=relative_angle if name == "D405" else None,
                            intrinsics_constant=True)
    return dict(status="EPISODE_REPORTED_CAMERA_RIG_PASS", cameras=result,
                scope="REPORTED_EXTRINSIC_RIGIDITY_AND_NONEMPTY_IMAGES_ONLY",
                calibration_verified=False, renderer_projection_consistency_verified=False,
                hardware_safety_verified=False)
