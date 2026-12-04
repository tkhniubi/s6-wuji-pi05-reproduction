"""Bounded receive-only UDP and data-only JSONL recording/replay.

LAN allowlists filter addresses, they are not cryptographic authentication.
Untrusted/open networks require an independently secured transport.
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import json
from pathlib import Path
import socket
import time

from .protocol import (MAX_PACKET_BYTES, Packet, PacketError, finite_number,
                       packet_to_dict, parse_packet)

RECORD_SCHEMA = "chopsticks.sim_input_record.v1"
MAX_RECORD_BYTES = 20000


@dataclass(frozen=True)
class ReceivedPacket:
    packet: Packet
    received_monotonic_s: float
    source_ip: str
    source_port: int


class UdpPacketReceiver:
    """Does not send, discover devices, or enable any hardware."""

    def __init__(self, bind_host: str = "127.0.0.1", port: int = 8765,
                 allowed_sources: tuple[str, ...] = ()):
        host = ipaddress.ip_address(bind_host)  # Deliberately no DNS lookup.
        if host.version != 4 or host.is_multicast:
            raise ValueError("bind_host must be a numeric unicast/unspecified IPv4 address")
        self.allowed_sources = frozenset(str(ipaddress.IPv4Address(ip)) for ip in allowed_sources)
        if any(ipaddress.ip_address(ip).is_unspecified or ipaddress.ip_address(ip).is_multicast
               or ip == "255.255.255.255" for ip in self.allowed_sources):
            raise ValueError("source allowlist requires explicit unicast addresses")
        if not host.is_loopback and not self.allowed_sources:
            raise ValueError("LAN binding requires an explicit source-IP allowlist")
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("port must be integer in [0,65535]")
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.bind((str(host), port))
            self._socket.setblocking(False)
        except Exception:
            self._socket.close()
            raise
        self.rejected_count = 0
        self.accepted_count = 0
        self.last_error = None

    @property
    def address(self) -> tuple[str, int]:
        return self._socket.getsockname()

    def poll(self, limit: int = 64) -> list[ReceivedPacket]:
        if type(limit) is not int or not 1 <= limit <= 4096:
            raise ValueError("poll limit must be in [1,4096]")
        result = []
        for _ in range(limit):
            try:
                data, address = self._socket.recvfrom(MAX_PACKET_BYTES + 1)
            except BlockingIOError:
                break
            received = time.monotonic()
            source_ip, source_port = address
            allowed = (source_ip in self.allowed_sources if self.allowed_sources else
                       ipaddress.ip_address(source_ip).is_loopback)
            try:
                if not allowed:
                    raise PacketError("source IP is not allowlisted")
                packet = parse_packet(data)
            except PacketError as exc:
                self.rejected_count += 1
                self.last_error = str(exc)
                continue
            self.accepted_count += 1
            result.append(ReceivedPacket(packet, received, source_ip, source_port))
        return result

    def close(self):
        self._socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class JsonlRecorder:
    """Exclusive create, bounded records/bytes; no overwrite or implicit mkdir."""

    def __init__(self, path: str | Path, max_records: int = 100000,
                 max_bytes: int = 100_000_000):
        if type(max_records) is not int or max_records <= 0 or type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("recording limits must be positive integers")
        self._stream = Path(path).open("x", encoding="utf-8", newline="\n")
        self.max_records = max_records
        self.max_bytes = max_bytes
        self.records_written = 0
        self.bytes_written = 0
        self._last_time = None

    def write(self, packet: Packet, received_monotonic_s: float,
              source_ip: str = "127.0.0.1", source_port: int = 0):
        stamp = finite_number(received_monotonic_s, "received_monotonic_s")
        if stamp < 0 or (self._last_time is not None and stamp < self._last_time):
            raise PacketError("recording receive timestamps must be nonnegative and monotonic")
        raw_packet = packet_to_dict(packet)
        parse_packet(raw_packet)
        source_ip = str(ipaddress.ip_address(source_ip))
        if type(source_port) is not int or not 0 <= source_port <= 65535:
            raise PacketError("source_port invalid")
        record = dict(record_schema=RECORD_SCHEMA, received_monotonic_s=stamp,
                      source_ip=source_ip, source_port=source_port, packet=raw_packet)
        line = json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
        size = len(line.encode("utf-8"))
        if size > MAX_RECORD_BYTES or self.records_written >= self.max_records or (
                self.bytes_written + size > self.max_bytes):
            raise PacketError("recording limit reached; stopped without overwriting")
        self._stream.write(line)
        self._stream.flush()
        self.records_written += 1
        self.bytes_written += size
        self._last_time = stamp

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def iter_replay(path: str | Path, max_records: int = 100000,
                max_bytes: int = 100_000_000):
    """Yield (seconds_from_first_receipt, parsed_packet), never execute file data.

    Does not sleep, arm, transmit, loop, or replace source timestamps. Consumers
    should use 1x playback; changing speed without clock mapping trips freshness.
    Parsing is incremental: prevalidate the complete file before arming if the
    consumer must guarantee no late malformed record can interrupt playback.
    """
    if type(max_records) is not int or max_records <= 0 or type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("replay limits must be positive integers")
    first = previous = None
    total = 0
    with Path(path).open("rb") as stream:
        count = 0
        while True:
            raw = stream.readline(MAX_RECORD_BYTES + 1)
            if not raw:
                return
            count += 1
            total += len(raw)
            if len(raw) > MAX_RECORD_BYTES or total > max_bytes or count > max_records:
                raise PacketError("replay limit exceeded")
            try:
                # Duplicate keys are rejected for the envelope and nested packet.
                from .protocol import _unique_object, _reject_constant
                record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                                    parse_constant=_reject_constant)
            except (UnicodeError, ValueError, RecursionError) as exc:
                raise PacketError(f"invalid JSONL record at line {count}") from exc
            expected = {"record_schema", "received_monotonic_s", "source_ip", "source_port", "packet"}
            if not isinstance(record, dict) or set(record) != expected or record["record_schema"] != RECORD_SCHEMA:
                raise PacketError(f"unsupported recording envelope at line {count}")
            try:
                ipaddress.ip_address(record["source_ip"])
            except (TypeError, ValueError) as exc:
                raise PacketError("invalid recorded source IP") from exc
            port = record["source_port"]
            if type(port) is not int or not 0 <= port <= 65535:
                raise PacketError("invalid recorded source port")
            stamp = finite_number(record["received_monotonic_s"], "received_monotonic_s")
            if stamp < 0 or (previous is not None and stamp < previous):
                raise PacketError("non-monotonic recording")
            if first is None:
                first = stamp
            previous = stamp
            yield stamp - first, parse_packet(record["packet"])
