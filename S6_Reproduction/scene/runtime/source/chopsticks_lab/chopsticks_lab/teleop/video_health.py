"""Bounded frozen-service HTTP observations with 021/022/023 client receipts.

Imports create no sockets. All remote ages are reported durations, not local
timestamps. The observer's own monotonic clock only measures its observations.
"""
from __future__ import annotations

import ipaddress
import json
import math
import re
import socket
import time

MAX_BODY = 32768
MAX_HEADER = 8192
MAX_INT = 2**53 - 1
HEALTH_SCHEMA = "focusvision.sim_video.health.v1"
RECEIPT_SCHEMA = "focusvision.sim_video.receiver_health.v1"
RECEIPT_APP_VERSIONS = frozenset(("0.2.1", "0.2.2", "0.2.3"))
CID = re.compile(r"[0-9a-f]{32}\Z")
FLAGS = ("display_enabled", "display_fresh", "application_focused", "application_paused",
         "xr_focused", "presence_known", "user_present", "exact_frame_association")
REPORT_KEYS = set(FLAGS) | {"schema", "app_version", "connection_id", "receipt_sequence",
    "receipt_token", "source", "scene_epoch", "source_sequence", "decoded_frames",
    "decoded_age_ms", "metadata_age_ms", "source_age_ms", "decode_fps"}


class HealthError(ValueError):
    """A bounded diagnostic error code; never includes the untrusted body."""


def _require(condition, reason="invalid_fields"):
    if not condition:
        raise HealthError(reason)


def _integer(value, maximum=MAX_INT):
    return type(value) is int and 0 <= value <= maximum


def _number(value, maximum=1e12, unknown=False):
    return type(value) in (int, float) and math.isfinite(value) and (
        (unknown and value == -1) or 0 <= value <= maximum)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate_key")
        result[key] = value
    return result


def _shape(value, depth=0):
    _require(depth <= 8, "json_depth")
    if type(value) is dict:
        _require(len(value) <= 40, "json_fields")
        for key, item in value.items():
            _require(len(key) <= 100, "json_key")
            _shape(item, depth + 1)
    elif type(value) is list:
        _require(len(value) <= 40, "json_items")
        for item in value:
            _shape(item, depth + 1)
    elif type(value) is str:
        _require(len(value) <= 256, "json_string")
    elif type(value) in (int, float):
        _require(math.isfinite(value) and abs(value) <= MAX_INT, "json_number")


def _report(value, connection_id):
    _require(type(value) is dict and value.keys() == REPORT_KEYS)
    _require(value["schema"] == RECEIPT_SCHEMA and type(value["app_version"]) is str
             and value["app_version"] in RECEIPT_APP_VERSIONS,
             "unsupported_version")
    _require(value["connection_id"] == connection_id and value["source"] in ("synthetic", "isaac"))
    _require(all(_integer(value[key]) and value[key] > 0 for key in ("receipt_sequence", "receipt_token")))
    _require(_integer(value["scene_epoch"], 2**31 - 1) and _integer(value["source_sequence"]))
    _require(_integer(value["decoded_frames"], 2**32 - 1))
    _require(all(_number(value[key], unknown=True) for key in ("decoded_age_ms", "metadata_age_ms", "source_age_ms")))
    _require(_number(value["decode_fps"], 1000))
    _require(all(type(value[key]) is bool for key in FLAGS) and not value["exact_frame_association"])


def parse_health(raw: bytes) -> dict:
    """Validate the actual frozen 021 /health shape without importing its server."""
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_BODY, "body_size")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        _shape(value)
        _require(type(value) is dict)
        _require(value["schema"] == HEALTH_SCHEMA and value["app_version"] == "0.2.1"
                 and value["receiver_health_schema"] == RECEIPT_SCHEMA, "unsupported_version")
        _require(value.keys() == {"schema", "app_version", "source", "peers", "max_peers", "fps_limit",
            "encoder", "supported_codecs", "peer_codecs", "source_frames", "source_rejected", "ingest_errors",
            "receiver_health_schema", "receiver_health"})
        _require(_integer(value["max_peers"], 2) and value["max_peers"] >= 1)
        _require(_integer(value["peers"], value["max_peers"]) and _number(value["fps_limit"], 1000))
        _require(value["encoder"] == "aiortc/software" and value["supported_codecs"] == ["H264", "VP8"])
        _require(type(value["peer_codecs"]) is list and len(value["peer_codecs"]) == value["peers"]
                 and all(item in ("H264", "VP8") for item in value["peer_codecs"]))
        _require(all(_integer(value[key]) for key in ("source_frames", "source_rejected", "ingest_errors")))
        source = value["source"]
        _require(type(source) is dict and source.keys() == {"schema", "sequence", "scene_epoch", "sim_time_s",
            "source_age_ms", "source_fresh", "source", "width", "height", "layout"})
        _require(source["schema"] == "focusvision.sim_video.meta.v1"
                 and source["source"] in ("synthetic", "isaac"))
        _require(_integer(source["sequence"]) and _integer(source["scene_epoch"], 2**31 - 1))
        _require(_number(source["sim_time_s"]) and _number(source["source_age_ms"]))
        _require(type(source["source_fresh"]) is bool and type(source["width"]) is int
                 and type(source["height"]) is int and (source["width"], source["height"]) == (1280, 360)
                 and source["layout"] == "overview_left_wrist_right")
        peers = value["receiver_health"]
        _require(type(peers) is list and len(peers) == value["peers"])
        seen = set()
        for peer in peers:
            _require(type(peer) is dict and peer.keys() == {"connection_id", "receipt_supported_observed",
                "observed_receipt_healthy", "diagnostic_only", "exact_frame_association", "reasons", "accepted",
                "rejected", "duplicate_challenges", "last_rejection", "last_seen_receipt_sequence",
                "challenge_history_size", "receipt_age_ms", "decoded_advance_age_ms", "last_report"})
            cid = peer["connection_id"]
            _require(type(cid) is str and CID.fullmatch(cid) is not None and cid not in seen)
            seen.add(cid)
            _require(all(type(peer[key]) is bool for key in ("receipt_supported_observed", "observed_receipt_healthy")))
            _require(peer["diagnostic_only"] is True and peer["exact_frame_association"] is False)
            _require(type(peer["reasons"]) is list and all(type(item) is str for item in peer["reasons"]))
            _require(peer["last_rejection"] is None or type(peer["last_rejection"]) is str)
            _require(all(_integer(peer[key]) for key in ("accepted", "rejected", "duplicate_challenges", "last_seen_receipt_sequence")))
            _require(_integer(peer["challenge_history_size"], 32))
            _require(all(_number(peer[key], unknown=True) for key in ("receipt_age_ms", "decoded_advance_age_ms")))
            _require(peer["receipt_supported_observed"] == (peer["last_report"] is not None))
            if peer["last_report"] is not None:
                _report(peer["last_report"], cid)
        return value
    except (KeyError, TypeError, UnicodeError, RecursionError, OverflowError, ValueError) as exc:
        if isinstance(exc, HealthError):
            raise
        raise HealthError("invalid_json_or_fields") from exc


def validate_target(host: str, port: int, *, allow_external_host=False):
    """Literal loopback or explicitly opted-in RFC1918; no DNS/redirect/proxy."""
    try:
        address = ipaddress.IPv4Address(host)
    except (ValueError, TypeError) as exc:
        raise HealthError("literal_ipv4_required") from exc
    private = any(address in ipaddress.IPv4Network(net) for net in ("192.0.2.1/8", "172.16.0.0/12", "192.0.2.1/16"))
    _require(address.is_loopback or (allow_external_host is True and private), "external_host_not_allowed")
    _require(type(port) is int and 1024 <= port <= 65535, "invalid_port")


def fetch_health(host="127.0.0.1", port=8088, *, timeout=0.75, allow_external_host=False) -> bytes:
    """One read-only HTTP GET, absolute timeout, capped headers/body, no DNS call.

    Intentionally supports only the frozen server's Content-Length JSON reply.
    Chunking, compression, redirects and connection reuse are refused.
    """
    validate_target(host, port, allow_external_host=allow_external_host)
    _require(_number(timeout, 2) and timeout > 0, "invalid_timeout")
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        def remaining():
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("health_deadline")
            connection.settimeout(left)

        remaining()
        connection.connect((host, port))
        remaining()
        connection.sendall((f"GET /health HTTP/1.1\r\nHost: {host}:{port}\r\n"
                            "Accept: application/json\r\nConnection: close\r\n\r\n").encode("ascii"))
        data = bytearray()
        while b"\r\n\r\n" not in data:
            remaining()
            chunk = connection.recv(1024)
            _require(bool(chunk), "http_truncated")
            data.extend(chunk)
            _require(len(data.split(b"\r\n\r\n", 1)[0]) <= MAX_HEADER, "http_headers_size")
        head, body = bytes(data).split(b"\r\n\r\n", 1)
        lines = head.split(b"\r\n")
        _require(re.fullmatch(rb"HTTP/1\.[01] 200(?: [^\r\n]*)?", lines[0]) is not None, "http_status")
        headers = {}
        for line in lines[1:]:
            key, separator, item = line.partition(b":")
            key = key.lower()
            _require(bool(separator) and key not in headers, "http_headers")
            headers[key] = item.strip()
        _require(b"transfer-encoding" not in headers and b"content-encoding" not in headers, "http_encoding")
        _require(headers.get(b"content-type", b"").split(b";", 1)[0] == b"application/json", "http_content_type")
        length = headers.get(b"content-length", b"")
        _require(re.fullmatch(rb"[0-9]{1,6}", length) is not None, "http_length")
        length = int(length)
        _require(0 < length <= MAX_BODY and len(body) <= length, "body_size")
        chunks = bytearray(body)
        while len(chunks) < length:
            remaining()
            chunk = connection.recv(min(4096, length - len(chunks)))
            _require(bool(chunk), "http_truncated")
            chunks.extend(chunk)
        return bytes(chunks)


class HealthObserver:
    """Pin one peer; classify remote diagnostics, not permission to control."""

    def __init__(self, connection_id=None):
        _require(connection_id is None or (type(connection_id) is str and CID.fullmatch(connection_id)), "invalid_connection_id")
        self.connection_id = connection_id
        self._value = None
        self._received_at = None
        self._source_rate = None
        self._error = None

    def observe(self, raw: bytes, *, now: float):
        _require(_number(now), "invalid_local_time")
        value = parse_health(raw)
        if self._received_at is not None:
            _require(now >= self._received_at, "local_time_reversed")
        self._source_rate = None
        if self._value is not None and now > self._received_at:
            old, source = self._value["source"], value["source"]
            delta = value["source_frames"] - self._value["source_frames"]
            if (old["source"], old["scene_epoch"]) == (source["source"], source["scene_epoch"]) and delta >= 0:
                interval = now - self._received_at
                # Meaningless tiny intervals/absurd counts must not create Inf.
                estimate = delta / interval if interval >= .001 else None
                self._source_rate = estimate if estimate is not None and estimate <= 1e6 else None
        if self.connection_id is None and value["peers"] == 1:
            self.connection_id = value["receiver_health"][0]["connection_id"]
        self._value, self._received_at, self._error = value, now, None
        return self.snapshot(now=now)

    def failed(self, reason="http_unavailable"):
        _require(reason in ("http_unavailable", "invalid_health", "unsupported_version"), "invalid_error")
        self._error = reason

    def snapshot(self, *, now: float):
        _require(_number(now) and (self._received_at is None or now >= self._received_at), "invalid_local_time")
        result = {"status": "WAITING", "diagnostic_only": True, "control_ready": False,
            "headset_verified": False, "exact_frame_association": False,
            "connection_id": self.connection_id, "protocol_supported": self._value is not None,
            "local_observation_age_ms": None if self._received_at is None else (now - self._received_at) * 1000,
            "remote_ages_clock": "REPORTED_DURATIONS_NOT_LOCAL_TIMESTAMPS",
            "source_fps_poll_estimate": self._source_rate, "reasons": []}
        if self._error or (self._received_at is not None and now - self._received_at >= 1.5):
            result.update(status="UNSUPPORTED" if self._error == "unsupported_version" else "STALE",
                          reasons=[self._error or "local_observation_stale"])
            return result
        if self._value is None:
            result["reasons"] = ["no_observation"]
            return result
        value, source = self._value, self._value["source"]
        result.update(source=source["source"], scene_epoch=source["scene_epoch"], source_sequence=source["sequence"],
            source_age_ms_server_reported=source["source_age_ms"], source_fresh_server_reported=source["source_fresh"],
            fps_limit=value["fps_limit"], source_frames=value["source_frames"], source_rejected=value["source_rejected"],
            ingest_errors=value["ingest_errors"])
        if self.connection_id is None and value["peers"] > 1:
            result.update(status="AMBIGUOUS", reasons=["multiple_peers_require_connection_id"])
            return result
        peer = next((item for item in value["receiver_health"] if item["connection_id"] == self.connection_id), None)
        if peer is None:
            result["reasons"] = ["pinned_peer_missing" if self.connection_id else "no_peer"]
            return result
        report = peer["last_report"]
        result.update(accepted=peer["accepted"], rejected=peer["rejected"], last_rejection=peer["last_rejection"],
            receipt_age_ms_server_reported=peer["receipt_age_ms"], decoded_advance_age_ms_server_reported=peer["decoded_advance_age_ms"],
            observed_receipt_healthy_server_reported=peer["observed_receipt_healthy"], reasons=list(peer["reasons"]))
        if report is None:
            result["reasons"] = list(dict.fromkeys(result["reasons"] + ["no_supported_receipt"]))
            return result
        result.update(receiver_app_version_reported=report["app_version"],
            decode_fps_receiver_reported=report["decode_fps"], decoded_frames_receiver_reported=report["decoded_frames"],
            decoded_age_ms_receiver_reported=report["decoded_age_ms"], metadata_age_ms_receiver_reported=report["metadata_age_ms"],
            receipt_sequence=report["receipt_sequence"], display_enabled=report["display_enabled"], display_fresh=report["display_fresh"],
            application_focused=report["application_focused"], application_paused=report["application_paused"],
            xr_focused=report["xr_focused"], presence_known=report["presence_known"], user_present=report["user_present"])
        # Age this cached observation conservatively on OUR clock. The fields
        # above remain the original remote durations; no clock offsets assumed.
        elapsed_ms = result["local_observation_age_ms"]
        consistent = (source["source_fresh"] and source["source_age_ms"] + elapsed_ms <= 500 and peer["accepted"] > 0
            and peer["receipt_age_ms"] >= 0 and peer["receipt_age_ms"] + elapsed_ms < 1500
            and peer["decoded_advance_age_ms"] >= 0 and peer["decoded_advance_age_ms"] + elapsed_ms < 2000
            and report["decoded_age_ms"] + peer["receipt_age_ms"] + elapsed_ms < 2000 and report["decoded_age_ms"] >= 0
            and report["metadata_age_ms"] + peer["receipt_age_ms"] + elapsed_ms < 2000 and report["metadata_age_ms"] >= 0
            and report["source"] == source["source"] and report["scene_epoch"] == source["scene_epoch"]
            and report["source_sequence"] <= source["sequence"] and 0 <= report["source_age_ms"] <= 500
            and all(report[key] for key in FLAGS if key not in ("application_paused", "exact_frame_association"))
            and not report["application_paused"])
        if peer["observed_receipt_healthy"] and consistent and not result["reasons"]:
            result["status"] = "DIAGNOSTIC_HEALTHY"
        else:
            result["status"] = "STALE"
            if not result["reasons"]:
                result["reasons"] = ["diagnostic_checks_not_satisfied"]
        return result
