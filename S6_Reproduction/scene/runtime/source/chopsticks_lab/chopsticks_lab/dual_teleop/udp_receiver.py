"""Receive-only UDP worker with Linux kernel RX timestamps; no root required.

Clock domains stay explicit: headset monotonic, host realtime (kernel), and
host monotonic (worker/control). Kernel timestamps are software RX timestamps,
not NIC hardware timestamps or synchronized headset/host clocks.
"""
from collections import deque
from dataclasses import dataclass, replace
import socket
import struct
import sys
import threading
import time


@dataclass(frozen=True)
class ReceivedDatagram:
    data: bytes
    received_monotonic_s: float
    kernel_realtime_ns: int | None
    dequeued_monotonic_s: float
    dequeued_realtime_ns: int
    clock_status: str
    socket_drops: int | None = None
    overflow_before: int = 0
    decoded_sat1: object = None
    decode_error: str | None = None

    def timing(self, consumed_at):
        return dict(kernel_rx_realtime_ns=self.kernel_realtime_ns,
                    estimated_kernel_rx_monotonic_s=self.received_monotonic_s,
                    worker_dequeue_monotonic_s=self.dequeued_monotonic_s,
                    worker_dequeue_realtime_ns=self.dequeued_realtime_ns,
                    control_consume_monotonic_s=consumed_at,
                    kernel_to_worker_ms=1000*(self.dequeued_monotonic_s-self.received_monotonic_s),
                    worker_to_control_ms=1000*(consumed_at-self.dequeued_monotonic_s),
                    timestamp_status=self.clock_status, socket_drop_counter=self.socket_drops,
                    application_queue_overflow=self.overflow_before)


class TimestampedReceiver:
    def __init__(self, bind, port, source_ip=None, *, capacity=2048, diagnostics=None):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('invalid UDP queue capacity')
        self.source_ip, self.capacity, self.diagnostics = source_ip, capacity, diagnostics
        self.queue, self.lock, self.stop_event = deque(), threading.Lock(), threading.Event()
        self.overflow = self.pending_overflow = self.received = self.filtered = 0
        self.error = None
        self.socket_drops = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.timestamp_option = None
        self.overflow_option = None
        try:
            # No REUSEPORT / REUSEADDR: never share a physical control socket.
            self.sock.bind((bind, port))
            self.sock.settimeout(.05)
            if sys.platform.startswith('linux'):
                option = getattr(socket, 'SO_TIMESTAMPNS', 35)
                try:
                    self.sock.setsockopt(socket.SOL_SOCKET, option, 1)
                    self.timestamp_option = option
                except OSError:
                    pass
                try:
                    option = getattr(socket, 'SO_RXQ_OVFL', 40)
                    self.sock.setsockopt(socket.SOL_SOCKET, option, 1)
                    self.overflow_option = option
                except OSError:
                    pass
        except Exception:
            self.sock.close()
            raise
        self.thread = threading.Thread(target=self._run, name='tracker-udp-rx', daemon=True)
        self.thread.start()

    def _log(self, packet):
        if self.diagnostics is None:
            return
        row = dict(kind='UDP_RX', **packet.timing(packet.dequeued_monotonic_s))
        # This log exists during practice too. No raw poses/images are required.
        try:
            if packet.decode_error:
                raise ValueError(packet.decode_error)
            source = packet.decoded_sat1
            if source is None:
                from .sat1_protocol import decode_packet
                source = decode_packet(packet.data)
            row.update(packet_seq=source.packet_seq, sender_monotonic_s=source.send_monotonic_s,
                       session_uuid=str(source.session_uuid), world_uuid=str(source.world_uuid),
                       common_ready=source.common_ready,
                       roles={r.label: dict(ready=r.ready, pose_seq=r.complete_pose_seq,
                           pose_time=r.complete_pose_time) for r in source.roles if r.binding_source})
        except (ValueError, TypeError) as exc:
            row['decode_error'] = str(exc)
        self.diagnostics.enqueue(row)

    def _run(self):
        try:
            while not self.stop_event.is_set():
                try:
                    data, ancillary, flags, address = self.sock.recvmsg(16384, 256)
                except socket.timeout:
                    continue
                dequeue_mono, dequeue_wall = time.monotonic(), time.time_ns()
                if self.source_ip is not None and address[0] != self.source_ip:
                    self.filtered += 1
                    continue
                if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                    raise ValueError('truncated UDP payload or timestamp')
                kernel_ns = None
                for level, kind, value in ancillary:
                    if level != socket.SOL_SOCKET:
                        continue
                    if kind == self.timestamp_option and len(value) >= struct.calcsize('@ll'):
                        seconds, nanos = struct.unpack_from('@ll', value)
                        kernel_ns = seconds*1_000_000_000+nanos
                    elif kind == self.overflow_option and len(value) >= 4:
                        self.socket_drops = struct.unpack_from('=I', value)[0]
                age = (dequeue_wall-kernel_ns)/1e9 if kernel_ns is not None else 0.
                # Reject impossible wall/monotonic bridging instead of hiding
                # negative age after a realtime clock adjustment.
                stable = kernel_ns is not None and 0 <= age <= 60.
                packet = ReceivedDatagram(data, dequeue_mono-age if stable else dequeue_mono,
                    kernel_ns, dequeue_mono, dequeue_wall,
                    'KERNEL_SOFTWARE_RX' if stable else 'USERSPACE_FALLBACK_CLOCK_OR_TIMESTAMP',
                    self.socket_drops)
                # Decode once on the receive worker; identity, sequence,
                # freshness and all intervening invalid-state checks still run
                # on the control owner. Immutable decoded fields share the bytes.
                if data.startswith(b'SAT1'):
                    from .sat1_protocol import decode_packet
                    try: packet = replace(packet, decoded_sat1=decode_packet(data))
                    except (ValueError, TypeError) as exc:
                        packet = replace(packet, decode_error=str(exc))
                with self.lock:
                    if len(self.queue) >= self.capacity:
                        self.queue.popleft()
                        self.overflow += 1
                        self.pending_overflow += 1
                    self.queue.append(packet)
                    self.received += 1
                self._log(packet)
        except (OSError, ValueError) as exc:
            if not self.stop_event.is_set():
                self.error = repr(exc)

    def drain(self):
        with self.lock:
            packets = list(self.queue)
            self.queue.clear()
            if packets and self.pending_overflow:
                packets[0] = replace(packets[0], overflow_before=self.pending_overflow)
                self.pending_overflow = 0
        if packets and self.diagnostics is not None:
            now = time.monotonic()
            self.diagnostics.enqueue(dict(kind='UDP_CONSUME', control_consume_monotonic_s=now,
                count=len(packets), first_worker_monotonic_s=packets[0].dequeued_monotonic_s,
                last_worker_monotonic_s=packets[-1].dequeued_monotonic_s,
                max_worker_to_control_ms=1000*(now-packets[0].dequeued_monotonic_s),
                overflow_before=packets[0].overflow_before))
        return packets

    def status(self):
        with self.lock:
            queued = len(self.queue)
        return dict(received=self.received, queued=queued, capacity=self.capacity,
                    application_overflow=self.overflow, socket_drop_counter=self.socket_drops,
                    source_filtered=self.filtered, error=self.error,
                    kernel_timestamps_enabled=self.timestamp_option is not None)

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=1.)
        self.sock.close()
        if self.thread.is_alive():
            raise RuntimeError('UDP receiver did not stop')
