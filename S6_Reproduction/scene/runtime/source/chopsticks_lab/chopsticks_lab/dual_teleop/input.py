"""Side-explicit, receive-only simulation input. No ROS or robot driver imports."""
from dataclasses import dataclass, replace
import json
import math
import socket
import time

from ..teleop.protocol import WUJI_JOINT_NAMES
from .tracker044.dual_engine import DualConfig, DualEngine
from .tracker044.dual_protocol import decode_dual
from .tracker044.transforms import Pose
from .glove_config import GLOVES, SDK_VERSION, BINDING_SHA256

SIDES = ("left", "right")
SCHEMA = "chopsticks.dual_glove.v1"


def sample_sim_inputs(receivers, *, read_clock=time.monotonic):
    """Timestamp a completed receive batch, not the beginning of a render tick.

    A local sender may produce a datagram while feedback/geometry is being
    sampled. Evaluating that datagram with an older clock falsely makes it a
    future sample. Physics does not advance during this synchronous SIM batch.
    This does not change source timestamps or the stale/future checks.
    """
    batches = {kind: receiver.drain() for kind, receiver in receivers.items()}
    return batches, read_clock()


class LocalSimEngine(DualEngine):
    """Atomic synchronous feedback/input sampling before a SIMULATION tick.

    Physics does not advance during Kit rendering. Evaluate expiration after
    sampling the current simulated state and newest datagram, not half-way
    through replacing the previous snapshot. Wire ordering/age/identity checks
    remain in receive(); step() always checks freshness before producing goals.
    Never use this subclass for a robot with independently running dynamics.
    """
    snapshot_in_progress = False

    def _expire(self, now):
        if not self.snapshot_in_progress: super()._expire(now)


def joint_names(side):
    if side not in SIDES:
        raise ValueError("unknown hand side")
    return tuple(("l_" + name[2:]) if side == "left" else name for name in WUJI_JOINT_NAMES)


def finite_vector(values, n):
    if not isinstance(values, (list, tuple)) or len(values) != n:
        raise ValueError("invalid vector length")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError("nonfinite or nonnumeric vector")
    return tuple(float(v) for v in values)


@dataclass(frozen=True)
class HandSample:
    side: str
    session: str
    seq: int
    source_time: float
    positions: tuple
    confidence: float


def decode_hand(data, *, allow_synthetic=False):
    if len(data) > 8192:
        raise ValueError("oversize glove packet")
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("duplicate key")
            result[k] = v
        return result
    d = json.loads(data, object_pairs_hook=unique)
    if not isinstance(d, dict) or d.get("schema") != SCHEMA or d.get("side") not in SIDES:
        raise ValueError("unsupported glove schema/side")
    side = d["side"]
    if d.get("glove_sn") != GLOVES[side]:
        raise ValueError("wrong physical glove binding")
    if d.get("synthetic") is not False and not (allow_synthetic and d.get("synthetic") is True):
        raise ValueError("synthetic input not permitted")
    if d.get("sdk_version") != SDK_VERSION or d.get("frame_id") != side[0] + "_wrist":
        raise ValueError("wrong SDK or skeleton frame")
    if d.get("binding_sha256", BINDING_SHA256) != BINDING_SHA256:
        raise ValueError("sender and receiver glove bindings differ; restart both")
    if tuple(d.get("joint_names", ())) != joint_names(side):
        raise ValueError("wrong 20-axis semantic joint order")
    q = finite_vector(d.get("positions_rad"), 20)
    # This outer plausibility check does not replace imported per-joint limits.
    if any(abs(x) > 3.2 for x in q):
        raise ValueError("implausible hand joint target")
    session, seq = d.get("session"), d.get("seq")
    if not isinstance(session, str) or not 1 <= len(session) <= 128 or type(seq) is not int or seq < 0:
        raise ValueError("invalid glove session/sequence")
    stamp, confidence = finite_vector([d.get("source_monotonic_s"), d.get("confidence_min")], 2)
    if stamp < 0 or not 0 <= confidence <= 1:
        raise ValueError("invalid timestamp/confidence")
    return HandSample(side, session, seq, stamp, q, confidence)


class HandInbox:
    """Local sender uses host monotonic time; never refresh a cached frame's age."""
    def __init__(self, timeout=.25, allow_synthetic=False):
        self.timeout, self.allow_synthetic = timeout, allow_synthetic
        self.samples = {}
        self.retired = {s: set() for s in SIDES}
        self.generation = 0
        self.valid_after = -math.inf

    def receive(self, data, now):
        sample = decode_hand(data, allow_synthetic=self.allow_synthetic)
        if not 0 <= now - sample.source_time <= self.timeout:
            raise ValueError("stale/future glove frame")
        old = self.samples.get(sample.side)
        if sample.session in self.retired[sample.side]:
            raise ValueError("retired glove session")
        if old and sample.session == old.session:
            if sample.seq <= old.seq or sample.source_time <= old.source_time:
                raise ValueError("duplicate/reordered glove frame")
        elif old:
            if len(self.retired[sample.side]) >= 32:
                raise ValueError("too many glove sessions; restart")
            self.retired[sample.side].add(old.session)
            self.generation += 1
        self.samples[sample.side] = sample

    def fresh(self, now):
        return all(self.fresh_side(s, now) for s in SIDES)

    def fresh_side(self, side, now):
        return (side in self.samples and self.samples[side].source_time > self.valid_after
                and 0 <= now-self.samples[side].source_time <= self.timeout)


class SimCoordinator:
    """Reuse the physical tracker coordinator, acknowledging only a simulated backend.

    X/right and Y/left gate only arms. Each glove independently drives its hand;
    missing/stale glove data holds only that hand, without faulting the arms.
    A simulation scene reset pauses fingers until explicitly enabled again.
    """
    def __init__(self, b_from_w=(0., 0., 0., 1.), require_gloves=True, allow_synthetic=False, local_controls=False):
        defaults = DualConfig()
        engine_class = LocalSimEngine if local_controls else DualEngine
        self.engine = engine_class(DualConfig(**{
            s: replace(getattr(defaults, s), b_from_w_rotation=tuple(b_from_w)) for s in SIDES}))
        self.hands = HandInbox(allow_synthetic=allow_synthetic)
        self.require_gloves = require_gloves
        self.hands_enabled = require_gloves
        self.backend = "RUN"  # A local simulated gate, NEVER a ROS service.
        self.rejects = 0
        self.hand_generation = 0
        self.reset_tracker_cutoff = None
        self.local_controls = local_controls
        self.arm_enabled = {s: False for s in SIDES}
        self.local_release_pending = {s: True for s in SIDES}
        self.hand_enabled = {s: False for s in SIDES}
        self.hand_valid_after = {s: -math.inf for s in SIDES}

    def set_arm_enabled(self, side, enabled):
        self.arm_enabled[side] = bool(enabled)
        # A new ON edge must observe a fresh release then a press in the pure
        # coordinator, even if toggled twice between consecutive UDP packets.
        self.local_release_pending[side] = True

    def set_hand_enabled(self, side, enabled, now):
        self.hand_enabled[side] = bool(enabled and self.require_gloves)
        self.hand_valid_after[side] = now
        self.hands_enabled = any(self.hand_enabled.values())

    def reset_tracker(self, now):
        """Forget motion anchors, not packet ordering; require a new release/press.

        The caller restores local simulation state before providing feedback.
        This has no connection to a real robot reset or backend service.
        """
        old = self.engine
        if not math.isfinite(now) or now < old.clock:
            raise ValueError("invalid scene reset time")
        new = type(old)(old.cfg)
        # Keep anti-replay context and sequence watermarks across a scene reset.
        for field in ("context", "packet_seq", "sent", "clock_offset"):
            setattr(new, field, getattr(old, field))
        new.retired = old.retired.copy()
        new.clock = now
        for side in SIDES:
            new.arms[side].history = old.arms[side].history
            new.arms[side].binding = old.arms[side].binding
        new.reason = "scene_reset_release_X_Y_then_press"
        self.engine, self.backend = new, "RUN"
        self.reset_tracker_cutoff = ((old.context, now-old.clock_offset)
            if old.context is not None and old.clock_offset is not None else None)

    def reset_scene(self, now):
        self.reset_tracker(now)
        self.hands.valid_after = now
        self.hands_enabled = False
        self.hand_generation = self.hands.generation
        for s in SIDES:
            self.set_arm_enabled(s,False)
            self.set_hand_enabled(s,False,now)

    def enable_hands(self, enabled, now):
        self.hands_enabled = bool(enabled and self.require_gloves)
        # Never re-use a packet cached before an operator pause/resume.
        self.hands.valid_after = now
        if self.local_controls:
            for s in SIDES: self.set_hand_enabled(s,enabled,now)

    def hand_active(self, side, now):
        if self.local_controls:
            return (self.hand_enabled[side] and self.hands.fresh_side(side,now)
                    and self.hands.samples[side].source_time > self.hand_valid_after[side])
        return self.hands_enabled and self.hands.fresh_side(side, now)

    def feedback(self, poses, now):
        self.engine.update_feedback(poses, now)
        self.engine.update_fsm(self.backend, now)

    def sim_snapshot(self, poses, tracker_packets, glove_packets, now):
        if not self.local_controls: raise RuntimeError('snapshot is GUI simulation-only')
        self.engine.snapshot_in_progress = True
        try:
            self.feedback(poses,now)
            for data in glove_packets:self.hand(data,now)
            # Drop queued obsolete Tracker poses rather than execute a backlog.
            # The newest packet still undergoes original sequence/context/age
            # checks. Absence of a new packet does not extend its old deadline.
            if tracker_packets:self.tracker(tracker_packets[-1],now)
        finally:
            self.engine.snapshot_in_progress = False

    def tracker(self, data, now):
        try:
            packet = decode_dual(data)
        except (ValueError, TypeError):
            self.rejects += 1
            self.engine.fault("invalid_tracker_reference")
            return
        if self.reset_tracker_cutoff is not None:
            context, cutoff = self.reset_tracker_cutoff
            if packet.context == context and (packet.sent <= cutoff or any(
                    sample.pose_time <= cutoff or (not self.local_controls and sample.clutch_time <= cutoff)
                    for sample in packet.arms.values())):
                # A newly delivered datagram can still contain pre-reset input.
                # Discard it without treating an old release as re-arming.
                self.rejects += 1
                return
        if self.local_controls:
            # Only clutch provenance changes to LOCAL_UI. Never renew pose
            # timestamps, validity, ordering, world identity or tracker roles.
            arms = {}
            for side, sample in packet.arms.items():
                pressed = self.arm_enabled[side] and not self.local_release_pending[side]
                arms[side] = replace(sample, pressed=pressed, clutch_valid=sample.valid,
                    controller_id=0, clutch_seq=packet.seq, clutch_time=packet.sent, clutch_age=0.)
                self.local_release_pending[side] = False
            packet = replace(packet, arms=arms)
        self.engine.receive(packet, now)

    def hand(self, data, now):
        try:
            self.hands.receive(data, now)
        except (ValueError, TypeError, KeyError):
            self.rejects += 1
            # Invalid packets never refresh the last valid sample's timestamp.
            # Glove failures must not disable unrelated Tracker/arm control.

    def step(self, now):
        self.hand_generation = self.hands.generation
        decision = self.engine.step(now)
        if decision.request_stop:
            self.backend = "IDLE"
            self.engine.stop_result(True, now)
            self.engine.update_fsm(self.backend, now)
        if decision.request_start:
            self.backend = "RUN"
            self.engine.start_result(True, now)
            self.engine.update_fsm(self.backend, now)
        if self.local_controls and self.engine.fault_latched:
            # Lost/rebound tracking never silently resumes a latched arm toggle.
            for s in SIDES: self.set_arm_enabled(s,False)
        return decision


class Receiver:
    def __init__(self, bind, port, source_ip=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # No SO_REUSE*: fail if the physical route already owns 9002.
            self.sock.bind((bind, port))
        except Exception:
            self.sock.close()
            raise
        self.sock.setblocking(False)
        self.source_ip = source_ip

    def drain(self):
        packets = []
        for _ in range(256):
            try:
                data, address = self.sock.recvfrom(16384)
            except BlockingIOError:
                break
            if self.source_ip is None or address[0] == self.source_ip:
                packets.append(data)
        return packets

    def close(self):
        self.sock.close()
