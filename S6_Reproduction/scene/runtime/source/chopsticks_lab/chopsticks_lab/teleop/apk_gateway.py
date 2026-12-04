"""Bounded Focus Vision recorder/adapter. Optional output is localhost SIM ONLY.

No real robot drivers, discovery or remote arm/reanchor. Replay never transmits.
Vendor diagnostics are kept separate from the stricter simulation adapter gate.
"""
from __future__ import annotations

import base64
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
import ipaddress
import json
import math
import os
from pathlib import Path
import socket
import stat
import time
import uuid

from .apk_vendor import load_capture_tools, load_vendor
from .apk_binding import ReceiverRoleBinding
from .apk_live_binding import probe_selected_tracker_binding, write_live_binding
from .protocol import SCHEMA, ControlPacket, finite_number, packet_to_dict
from .transport import JsonlRecorder


@dataclass(frozen=True)
class GatewayConfig:
    output: Path
    source_ip: str
    bind: str = "127.0.0.1"
    port: int = 9000
    duration: float = 30.
    max_packets: int = 10000
    max_bytes: int = 32 * 1024 * 1024
    forward_sim: bool = False
    sim_port: int = 8766
    role_binding: ReceiverRoleBinding | None = None
    use_selected_tracker_as_right_wrist: bool = False

    def validate(self):
        for label, value in (("source_ip", self.source_ip), ("bind", self.bind)):
            if not isinstance(value, str):
                raise ValueError(f"{label} must be an explicit numeric IPv4 string")
            address = ipaddress.IPv4Address(value)
            if address.is_multicast or int(address) == 0xffffffff or (label == "source_ip" and address.is_unspecified):
                raise ValueError(f"{label} must be a numeric unicast IPv4 (bind may be unspecified)")
        if type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError("port must be 0..65535; zero only for loopback tests")
        if self.port == 0 and not ipaddress.IPv4Address(self.bind).is_loopback:
            raise ValueError("ephemeral port only allowed on loopback")
        if not 0 < finite_number(self.duration, "duration") <= 300:
            raise ValueError("duration must be >0 and <=300 seconds")
        if type(self.max_packets) is not int or not 1 <= self.max_packets <= 30000:
            raise ValueError("max_packets must be 1..30000")
        if type(self.max_bytes) is not int or not 1 <= self.max_bytes <= 64 * 1024 * 1024:
            raise ValueError("max_bytes must be 1..67108864 raw bytes")
        if type(self.forward_sim) is not bool:
            raise ValueError("forward_sim must be bool")
        if type(self.sim_port) is not int or not 1 <= self.sim_port <= 65535:
            raise ValueError("sim_port must be 1..65535")
        if self.forward_sim and self.port == self.sim_port:
            raise ValueError("raw and internal ports must differ")
        if type(self.use_selected_tracker_as_right_wrist) is not bool:
            raise ValueError("use_selected_tracker_as_right_wrist must be bool")
        if self.use_selected_tracker_as_right_wrist and self.role_binding is not None:
            raise ValueError("live right-wrist selection and role_binding are mutually exclusive")
        if self.role_binding is not None:
            if not isinstance(self.role_binding, ReceiverRoleBinding):
                raise ValueError("role_binding must be a validated ReceiverRoleBinding")
            if self.role_binding.source_ip != self.source_ip:
                raise ValueError("role binding source_ip differs from gateway source filter")


class _Output:
    """Local safety guard and bounded evidence. No network socket by default."""
    def __init__(self, config, stack, capture, *, replay=False):
        self.config, self.capture, self.replay = config, capture, replay
        self.counts, self.reasons = Counter(), Counter()
        self.session = "apk-guard-" + uuid.uuid4().hex
        self.seq = 0
        self.paused = False
        self.socket = None
        if config.forward_sim:
            self.socket = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            self.socket.setblocking(False)
        self.internal = stack.enter_context(JsonlRecorder(
            config.output / "internal.jsonl", max_records=config.max_packets * 3 + 60010,
            max_bytes=128 * 1024 * 1024))
        self.events = stack.enter_context((config.output / "adapter.jsonl").open("x", encoding="utf-8"))

    def _send(self, packet):
        if self.socket:
            self.socket.sendto(json.dumps(packet_to_dict(packet), allow_nan=False,
                separators=(",", ":")).encode(), ("127.0.0.1", self.config.sim_port))
            self.counts["local_datagrams_sent"] += 1

    def pause(self, now, reason, *, force=False):
        if self.paused and not force:
            return
        self.paused = True
        self.seq += 1
        packet = ControlPacket(schema=SCHEMA, kind="control", side="right",
            source="apk_gateway_guard", session_id=self.session, space_epoch=0,
            seq=self.seq, source_time_s=now, tracking_valid=False, action="pause",
            metadata={"source_clock": "ubuntu_guard_monotonic_not_tracker_time", "replay": self.replay})
        # Stop before logging: even disk failure must attempt the local pause.
        self._send(packet)
        self.counts["pause_events"] += 1
        self.internal.write(packet, now)
        self.capture.write_line(self.events, {"event": "pause", "reason": str(reason)[:256],
                                            "received_monotonic_s": now})

    def apply(self, decision, now, *, record=True):
        if decision.invalidate:
            self.pause(now, decision.reason)  # Pause before potentially slow decision logging.
        if record:
            self.reasons[decision.reason] += 1
            self.capture.write_line(self.events, {
                "event": "adapter_decision", "accepted": decision.accepted,
                "eligible": decision.eligible, "reason": decision.reason,
                "invalidate": decision.invalidate, "context_changed": decision.context_changed,
                "received_monotonic_s": now, "has_new_packet": decision.packet is not None})
        if decision.packet is not None:
            if decision.invalidate or not decision.eligible or decision.packet.kind != "tracker":
                raise ValueError("adapter must only output a new eligible Tracker")
            packet = decision.packet
            if self.replay:
                packet = replace(packet, metadata={**packet.metadata, "replay": True})
            self.internal.write(packet, now)
            self._send(packet)
            self.counts["new_tracker_packets"] += 1
            self.paused = False  # Allows a subsequent fault to emit pause; never arms anything.


def _summary(config, output, audit, start, end, reason, error, *, replay, adapter, input_format=None):
    result = {
        "format": "chopsticks.apk_gateway_summary.v1", "mode": "offline_replay" if replay else "udp",
        "stop_reason": reason, "elapsed_wall_seconds": end - start,
        "source_ip_filter": config.source_ip, "forward_sim": config.forward_sim,
        "forward_target": ["127.0.0.1", config.sim_port] if config.forward_sim else None,
        "counts": dict(audit.counts), "diagnostic_gate_reasons": dict(audit.reasons),
        "adapter_counts": dict(output.counts), "adapter_reasons": dict(output.reasons),
        "arrival_intervals": (None if input_format == "wire-jsonl" else
                              output.capture.interval_summary(audit.intervals)),
        "timeline_semantics": ("APPLICATION_SEND_DERIVED_NOT_RECEIPT" if input_format == "wire-jsonl"
                               else "RECORDED_RECEIVER_MONOTONIC" if replay else "LIVE_RECEIVER_MONOTONIC"),
        "data_origin": "OFFLINE_INPUT_NOT_LIVE" if replay else "UNVERIFIED_NETWORK_INPUT",
        "hardware_commands_sent": 0, "actual_headset_verified": False,
        "receiver_role_binding": adapter.binding_metadata(),
        "receiver_role_binding_mode": ("explicit_live_selection" if config.use_selected_tracker_as_right_wrist
                                       else "explicit_file" if config.role_binding is not None else "none"),
        "limits": {"seconds": config.duration, "packets": config.max_packets, "raw_bytes": config.max_bytes},
        "limitations": ["No authentication: IP allowlist is only a trusted-LAN filter.",
            "No automatic arm/reanchor; stop/errors request local pause and recovery changes reference.",
            "No Android/Ubuntu clock mapping: absolute one-way latency and first-packet age unknown.",
            "Complete application observations are not proven hardware samples.",
            "Raw byte budget excludes bounded Base64/metadata and derived-file overhead.",
            "UDP pause delivery is not guaranteed; receiver watchdog and changed reference remain necessary."]}
    if error:
        result["error"] = error
    if replay:
        result["input_format"] = input_format
        result["audited_input_payload_bytes"] = result["counts"].pop("raw_recorded_bytes", 0)
        result["counts"]["raw_recorded_bytes"] = 0  # Input file is not copied or a new live capture.
        if input_format == "wire-jsonl":
            result["source_derived_replay_intervals"] = output.capture.interval_summary(audit.intervals)
    with (config.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return result


def run_gateway(config: GatewayConfig, *, on_ready=None, on_binding=None):
    """Limited runtime with optional listening and sanitized binding notifications.

    The explicit live-selection mode pins exactly once. A restart is necessary
    after a device/session/reference mismatch; valid replacement packets never
    automatically acquire the previous Tracker's right-wrist role.
    """
    from .apk_adapter import ApkAdapter
    config.validate()
    vendor, capture = load_vendor(), load_capture_tools()
    config.output.mkdir(parents=False, exist_ok=False)
    adapter = ApkAdapter(vendor, role_binding=config.role_binding)
    waiting_for_binding = config.use_selected_tracker_as_right_wrist
    audit = capture.Audit(config.source_ip, .25)
    start, reason, error = time.monotonic(), "duration_limit", None
    output = None
    with ExitStack() as stack:
        output = _Output(config, stack, capture)
        raw = stack.enter_context((config.output / "raw.jsonl").open("x", encoding="utf-8"))
        decoded = stack.enter_context((config.output / "decoded.jsonl").open("x", encoding="utf-8"))
        receiver = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        try:
            output.pause(time.monotonic(), "gateway_start")
            receiver.bind((config.bind, config.port))
            start = time.monotonic()
            deadline = start + config.duration
            if on_ready:
                on_ready(receiver.getsockname())
            while True:
                now = time.monotonic()
                output.apply(adapter.poll(now), now, record=False)
                if now >= deadline:
                    break
                receiver.settimeout(min(.01, deadline - now))
                try:
                    data, peer = receiver.recvfrom(capture.MAX_DATAGRAM_BYTES)
                except socket.timeout:
                    continue
                now = time.monotonic()
                matched = audit.received(data, peer, now)
                if audit.counts["raw_recorded_bytes"] + len(data) > config.max_bytes:
                    audit.counts["limit_discarded_packets"] += 1
                    audit.counts["limit_discarded_bytes"] += len(data)
                    reason = "byte_limit"
                    break
                index = audit.counts["received_packets"]
                capture.write_line(raw, {"format": "focusvision.raw_udp.v1", "receive_index": index,
                    "receive_utc": capture.utc_now(), "receive_monotonic_seconds": now,
                    "source_ip": peer[0], "source_port": peer[1], "source_matched": matched,
                    "byte_length": len(data), "payload_base64": base64.b64encode(data).decode("ascii")})
                audit.counts["raw_recorded_packets"] += 1
                audit.counts["raw_recorded_bytes"] += len(data)
                capture.write_line(decoded, audit.decode(data, peer, now, index))
                if matched:
                    if waiting_for_binding:
                        probe = probe_selected_tracker_binding(vendor, data, now,
                            source_ip=peer[0], expected_source_ip=config.source_ip)
                        decision = probe.decision
                        if probe.binding is not None:
                            # Persist and announce the exact selection BEFORE
                            # any eligible output. Any file/callback failure
                            # takes the existing error+pause path, never output.
                            write_live_binding(probe.binding, config.output / "receiver_role_binding.json")
                            adapter = probe.adapter
                            waiting_for_binding = False
                            event = {"status": "RIGHT_WRIST_BOUND",
                                "receiver_role_binding": adapter.binding_metadata(),
                                "binding_file": "receiver_role_binding.json",
                                "confirmation_method": "explicit_live_selection_option",
                                "automatic_arm": False, "hardware_commands_sent": 0}
                            capture.write_line(output.events, {"event": "right_wrist_bound",
                                "received_monotonic_s": now, **event})
                            output.events.flush()
                            if on_binding:
                                on_binding(event)
                            # Binding persistence/notification may block on a
                            # slow disk or terminal. Do not forward the probed
                            # pose if it aged out while saving its audit.
                            forwarding_now = time.monotonic()
                            freshness = adapter.poll(forwarding_now)
                            if not freshness.eligible or freshness.invalidate:
                                decision = freshness
                                now = forwarding_now
                            if forwarding_now >= deadline:
                                reason = "duration_limit"
                                break
                    else:
                        decision = adapter.adapt(data, now, source_ip=peer[0])
                    output.apply(decision, now)
                # Wrong sources are recorded/budgeted but cannot modify the adapter.
                if audit.counts["raw_recorded_packets"] >= config.max_packets:
                    reason = "packet_limit"
                    break
                if audit.counts["raw_recorded_bytes"] >= config.max_bytes:
                    reason = "byte_limit"
                    break
        except KeyboardInterrupt:
            reason = "operator_interrupt"
        except Exception as exc:
            reason, error = "error", f"{type(exc).__name__}: {exc}"[:512]
        finally:
            try:
                output.pause(time.monotonic(), "gateway_stop_" + reason, force=True)
            except Exception as exc:
                reason, error = "error", (error or "") + f"; final pause/log: {type(exc).__name__}: {exc}"[:256]
    return _summary(config, output, audit, start, time.monotonic(), reason, error, replay=False, adapter=adapter)


def replay_gateway(config: GatewayConfig, input_path: Path, *, input_format="raw-jsonl"):
    """File-only adaptation, no sockets, no live output, retains diagnostic failures.

wire-jsonl is for explicit datagram fixtures: its replay timeline is derived from
application send times and cannot be labelled Ubuntu arrival or network latency.
"""
    from .apk_adapter import ApkAdapter
    config.validate()
    if config.use_selected_tracker_as_right_wrist:
        raise ValueError("offline replay cannot select or create a live right-wrist binding")
    if config.forward_sim:
        raise ValueError("offline replay cannot forward to any network endpoint")
    if input_format not in ("raw-jsonl", "wire-jsonl"):
        raise ValueError("explicit input_format required")
    input_path = Path(input_path)
    before = input_path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > 128 * 1024 * 1024:
        raise ValueError("replay input must be a bounded regular non-symlink file")
    vendor, capture = load_vendor(), load_capture_tools()
    config.output.mkdir(parents=False, exist_ok=False)
    adapter = ApkAdapter(vendor, role_binding=config.role_binding)
    audit = capture.Audit(config.source_ip, .25)
    start, reason, error = time.monotonic(), "end_of_file", None
    first = previous = None
    previous_session = previous_send = None
    with ExitStack() as stack:
        output = _Output(config, stack, capture, replay=True)
        decoded = stack.enter_context((config.output / "decoded.jsonl").open("x", encoding="utf-8"))
        try:
            # Never block opening a FIFO/device substituted after the precheck.
            fd = os.open(input_path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or opened.st_size > 128 * 1024 * 1024:
                raise ValueError("replay input is no longer a bounded regular file")
            if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise ValueError("replay input changed during opening")
            source = stack.enter_context(os.fdopen(fd, "rb", closefd=False))
            file_bytes = 0
            while True:
                line = source.readline(100001)
                if not line:
                    break
                file_bytes += len(line)
                if len(line) > 100000 or file_bytes > 128 * 1024 * 1024:
                    raise ValueError("replay JSONL line/file limit exceeded")
                if not line.strip():
                    continue
                record = vendor.parse_json(line.decode("utf-8"))
                if input_format == "raw-jsonl":
                    if not isinstance(record, dict) or record.get("format") != "focusvision.raw_udp.v1":
                        raise ValueError("expected raw UDP envelope")
                    data = base64.b64decode(record["payload_base64"], validate=True)
                    if type(record.get("byte_length")) is not int or record["byte_length"] != len(data):
                        raise ValueError("raw payload byte length mismatch")
                    now = finite_number(record["receive_monotonic_seconds"], "recorded receipt")
                    peer = (str(ipaddress.IPv4Address(record["source_ip"])), record["source_port"])
                    if type(peer[1]) is not int or not 0 <= peer[1] <= 65535:
                        raise ValueError("invalid recorded source port")
                else:
                    vendor.validate_packet(record)
                    data = line.rstrip(b"\r\n")
                    send = record["send_monotonic_time"]
                    same = previous_session == record["session_id"]
                    if same and send < previous_send:
                        raise ValueError("wire replay application clock regressed")
                    now = (previous + (send - previous_send if same else .000001)) if previous is not None else 0.
                    previous_session, previous_send = record["session_id"], send
                    peer = (config.source_ip, 0)
                if now < 0 or (previous is not None and now < previous):
                    raise ValueError("recorded receiver clock regressed")
                if len(data) > 65507:
                    raise ValueError("not a possible IPv4 UDP payload")
                first = now if first is None else first
                if now - first > config.duration:
                    reason = "recorded_duration_limit"
                    break
                if audit.counts["raw_recorded_bytes"] + len(data) > config.max_bytes:
                    reason = "byte_limit"
                    break
                if previous is None:
                    output.pause(now, "offline_replay_start")
                output.apply(adapter.poll(now), now, record=False)
                previous = now
                matched = audit.received(data, peer, now)
                index = audit.counts["received_packets"]
                audit.counts["raw_recorded_bytes"] += len(data)  # Input bytes audited, not copied output.
                capture.write_line(decoded, audit.decode(data, peer, now, index))
                if matched:
                    output.apply(adapter.adapt(data, now, source_ip=peer[0]), now)
                if index >= config.max_packets:
                    reason = "packet_limit"
                    break
        except Exception as exc:
            reason, error = "error", f"{type(exc).__name__}: {exc}"[:512]
        finally:
            output.pause(previous if previous is not None else 0., "offline_replay_stop", force=True)
    summary = _summary(config, output, audit, start, time.monotonic(), reason, error,
                       replay=True, adapter=adapter, input_format=input_format)
    return summary
