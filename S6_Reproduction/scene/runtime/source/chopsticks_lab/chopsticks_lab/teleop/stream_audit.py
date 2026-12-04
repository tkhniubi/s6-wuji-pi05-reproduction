"""Offline timing audit of the project's internal packets, not an APK decoder.

No sockets, hardware SDKs, clock replacement, coordinate mapping or interpolation.
Different source/session/epoch/kind streams are never combined into a clock.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import statistics

from .protocol import PacketError, finite_number, parse_packet

RECORD_SCHEMA = "chopsticks.sim_input_record.v1"
REPORT_SCHEMA = "chopsticks.stream_audit.v1"
FORMATS = ("internal-record", "internal-packet")
MAX_LINE_BYTES = 20000
MAX_CLOCK_SECONDS = 2**53 - 1  # Audit arithmetic sanity bound, not an APK field convention.


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PacketError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value):
    raise PacketError("non-finite JSON constant")


def _decode(raw, input_format):
    try:
        item = json.loads(raw, object_pairs_hook=_unique, parse_constant=_constant)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise PacketError("invalid_json") from exc
    receipt = None
    if input_format == "internal-record":
        expected = {"record_schema", "received_monotonic_s", "source_ip", "source_port", "packet"}
        if not isinstance(item, dict) or set(item) != expected or item["record_schema"] != RECORD_SCHEMA:
            raise PacketError("invalid_record_envelope")
        receipt = finite_number(item["received_monotonic_s"], "receipt")
        if receipt < 0:
            raise PacketError("negative_receipt")
        try:
            ipaddress.ip_address(item["source_ip"])
        except (ValueError, TypeError) as exc:
            raise PacketError("invalid_source_ip") from exc
        port = item["source_port"]
        if type(port) is not int or not 0 <= port <= 65535:
            raise PacketError("invalid_source_port")
        item = item["packet"]
    packet = parse_packet(item)
    if packet.source_time_s > MAX_CLOCK_SECONDS or (receipt is not None and receipt > MAX_CLOCK_SECONDS):
        raise PacketError("timestamp_exceeds_audit_arithmetic_bound")
    return packet, receipt


def _stats(values):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * .95
    lower = math.floor(index)
    upper = math.ceil(index)
    return dict(count=len(values), minimum=min(values), maximum=max(values),
                mean=statistics.fmean(values), median=statistics.median(values),
                p95=ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower))


def _payload(packet):
    if packet.kind == "tracker":
        return packet.position_m, packet.quaternion_xyzw
    if packet.kind == "hand":
        return tuple(sorted(zip(packet.joint_names, packet.joint_positions_rad)))
    return packet.action


def _rate(intervals, span):
    if span is None or span <= 0:
        return None
    value = intervals / span
    return value if math.isfinite(value) else None


class _Stream:
    def __init__(self, packet):
        identity = (*packet.identity, packet.kind, packet.side)
        digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        self.token = digest[:16]
        self.kind = packet.kind
        self.counts = Counter()
        self.first_source = self.last_source = None
        self.first_receipt = self.last_receipt = None
        self.seq_high_water = None
        self.last_payload = None
        self.frames = set()
        self.source_stamps = set()
        self.source_deltas = []
        self.receipt_deltas = []
        self.delay_growth = []
        self.last_declared_frame = None

    def add(self, packet, receipt):
        c = self.counts
        c["packets"] += 1
        c["tracking_valid" if packet.tracking_valid else "tracking_invalid"] += 1
        c["declared_replay_packets"] += int(packet.metadata.get("replay") is True)
        if self.seq_high_water is not None:
            if packet.seq == self.seq_high_water:
                c["seq_at_high_water_duplicate"] += 1
            elif packet.seq < self.seq_high_water:
                c["seq_below_high_water"] += 1
            elif packet.seq > self.seq_high_water + 1:
                c["sequence_gap_events"] += 1
                c["sequence_gap_slots"] += packet.seq - self.seq_high_water - 1
        self.seq_high_water = max(packet.seq, self.seq_high_water if self.seq_high_water is not None else packet.seq)
        stamp = packet.source_time_s
        if self.first_source is None:
            self.first_source = stamp
        if self.last_source is not None:
            delta = stamp - self.last_source
            c["source_time_nonincreasing"] += int(delta <= 0)
            if delta > 0:
                self.source_deltas.append(delta)
        self.source_stamps.add(stamp)
        self.last_source = stamp
        if receipt is not None:
            if self.first_receipt is None:
                self.first_receipt = receipt
            if self.last_receipt is not None:
                delta = receipt - self.last_receipt
                c["receipt_time_backward"] += int(delta < 0)
                c["receipt_time_equal"] += int(delta == 0)
                if delta >= 0:
                    self.receipt_deltas.append(delta)
            self.last_receipt = receipt
            # This is relative offset growth, NOT absolute network latency.
            self.delay_growth.append((receipt - self.first_receipt) - (stamp - self.first_source))
        frame_id = packet.metadata.get("source_frame_id")
        if frame_id is not None:
            # Wuji SDK frame_id='r_wrist' is a coordinate-frame label, NOT a
            # measurement counter. Its repetition must not be called stale data.
            c["packets_with_source_frame_label"] += 1
            self.frames.add(frame_id)
        if packet.kind == "tracker":
            if self.last_declared_frame is not None and packet.frame != self.last_declared_frame:
                c["coordinate_frame_changed_without_new_epoch"] += 1
            self.last_declared_frame = packet.frame
        payload = _payload(packet)
        if self.last_payload is not None:
            c["unchanged_payload_transitions"] += int(payload == self.last_payload)
        self.last_payload = payload

    def report(self):
        n = self.counts["packets"]
        span = max(self.source_stamps) - min(self.source_stamps)
        receive_span = None if self.first_receipt is None else self.last_receipt - self.first_receipt
        counts = dict(self.counts)
        return dict(stream_token=self.token, kind=self.kind, counts=counts,
                    valid_fraction=counts.get("tracking_valid", 0) / n,
                    source_span_s=span, distinct_source_timestamps=len(self.source_stamps),
                    distinct_timestamp_span_hz=_rate(len(self.source_stamps) - 1, span),
                    source_positive_interval_s=_stats(self.source_deltas),
                    received_span_s=receive_span,
                    received_packets_span_hz=_rate(n - 1, receive_span),
                    received_nonnegative_interval_s=_stats(self.receipt_deltas),
                    source_frame_labels_distinct=len(self.frames) if self.frames else None,
                    relative_clock_offset_growth_s=_stats(self.delay_growth),
                    absolute_latency_s=None,
                    independent_tracking_measurement_rate="NOT_VERIFIED")


def audit_jsonl(path: str | Path, *, input_format="internal-record", max_records=100000,
                max_bytes=100_000_000, max_streams=128):
    """Read bounded JSONL. Reject bad lines; never repair timestamps or packets.

    Limits stop the audit with an exception instead of silently truncating.
    Identifiers/IPs/poses are omitted from the report, but input SHA256 is kept.
    A stream audit is not an acceptance test of tracker hardware or APK mapping.
    """
    if input_format not in FORMATS:
        raise ValueError("explicit supported internal input format required")
    for label, value, cap in (("max_records", max_records, 1_000_000),
                               ("max_bytes", max_bytes, 1_000_000_000),
                               ("max_streams", max_streams, 1024)):
        if type(value) is not int or not 1 <= value <= cap:
            raise ValueError(f"{label} outside bounded range")
    streams = {}
    rejected = Counter()
    total = line_count = 0
    digest = hashlib.sha256()
    global_receipt_previous = None
    global_receipt_backwards = 0
    with Path(path).open("rb") as source:
        while True:
            raw = source.readline(MAX_LINE_BYTES + 1)
            if not raw:
                break
            line_count += 1
            total += len(raw)
            if len(raw) > MAX_LINE_BYTES or line_count > max_records or total > max_bytes:
                raise PacketError("audit input limit exceeded; no complete report")
            digest.update(raw)
            try:
                packet, receipt = _decode(raw, input_format)
            except PacketError:
                # Do not expose possibly sensitive input data inside exception text.
                rejected["invalid_format_or_packet"] += 1
                continue
            if receipt is not None:
                if global_receipt_previous is not None and receipt < global_receipt_previous:
                    global_receipt_backwards += 1
                global_receipt_previous = receipt
            key = (*packet.identity, packet.kind, packet.side)
            if key not in streams:
                if len(streams) >= max_streams:
                    raise PacketError("audit stream limit exceeded; no complete report")
                streams[key] = _Stream(packet)
            streams[key].add(packet, receipt)
    reports = [stream.report() for stream in streams.values()]
    issue_keys = ("tracking_invalid", "seq_at_high_water_duplicate", "seq_below_high_water", "sequence_gap_events",
                  "source_time_nonincreasing", "receipt_time_backward",
                  "coordinate_frame_changed_without_new_epoch")
    issues = bool(rejected or global_receipt_backwards or not reports or
                  any(any(item["counts"].get(key, 0) for key in issue_keys) for item in reports))
    return dict(report_schema=REPORT_SCHEMA, status="ISSUES_DETECTED" if issues else "FORMAT_AUDIT_COMPLETED",
                input_format=input_format, input_sha256=digest.hexdigest(), input_bytes=total,
                input_lines=line_count, accepted_packets=sum(s.counts["packets"] for s in streams.values()),
                rejected=dict(rejected), global_receipt_backward_transitions=global_receipt_backwards,
                streams=reports, apk_compatibility="NOT_VERIFIED", hardware_runtime="NOT_VERIFIED",
                limits=dict(max_records=max_records, max_bytes=max_bytes, max_streams=max_streams),
                caveats=["Source/receive span Hz is not guaranteed new tracking measurement Hz.",
                         "Sequence gaps are candidates, not proof of transport packet loss.",
                         "Unchanged poses can be stationary; they are not proof of stale tracking.",
                         "metadata.source_frame_id may be a coordinate label, not a unique measurement ID.",
                         "Clock offset growth includes drift; absolute latency is unknown without clock mapping.",
                         "Input identities are hashed and raw positions, IPs, sessions are omitted.",
                         "No data was transmitted, resampled, armed, or replayed by this audit."])
