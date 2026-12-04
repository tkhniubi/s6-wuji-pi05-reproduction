"""DTT1/1 (APK 0.4.4/code14) boundary; never accepts legacy JSON.

Layout reviewed against vivewuji 048b152, deliverables/focusvision-telemetry/0.4.4.
The sender clock is an application observation clock, not a sensor/host clock.
Cross-packet ordering and receiver-side expiration belong to DualEngine.
"""
from dataclasses import dataclass
import math
import struct

from .transforms import Pose

SIZE = 512
HEADER = struct.Struct('<4sHHHHiQd16s16sQIff')
ARM = struct.Struct('<5B3xiiQQ4d7fifiQddI28s32s')
SIDES = ('left', 'right')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical_text(block):
    value, terminator, padding = block.partition(b'\0')
    require(terminator and not any(padding), 'noncanonical_string')
    try:
        return value.decode('utf-8', errors='strict')
    except UnicodeError as exc:
        raise ValueError('invalid_utf8') from exc


def wrist_role(raw):
    return {'left wrist': 'left', 'wrist left': 'left', '左手腕': 'left', '左腕': 'left',
            'right wrist': 'right', 'wrist right': 'right', '右手腕': 'right', '右腕': 'right'}.get(
                raw.strip().lower().replace('_', ' '))


@dataclass(frozen=True)
class ArmSample:
    side: str
    role_valid: bool
    valid: bool
    clutch_valid: bool
    pressed: bool
    tracker_index: int
    device_id: int
    source_seq: int
    pose_seq: int
    read_time: float
    position_time: float
    rotation_time: float
    pose_time: float
    pose: Pose
    controller_id: int
    clutch_seq: int
    clutch_time: float
    role_time: float
    generation: int
    role_raw: str
    reported_serial: str
    pose_age: float
    clutch_age: float

    @property
    def binding(self):
        # Serial strings are diagnostic only; they may be SDK slot aliases.
        return self.tracker_index, self.device_id, self.generation, self.controller_id


@dataclass(frozen=True)
class DualPacket:
    seq: int
    sent: float
    context: tuple
    runtime_ready: bool
    arms: dict


def decode_dual(data, *, max_source_age_s=.25):
    require(0 < max_source_age_s <= .25, 'invalid_source_age_configuration')
    require(len(data) == SIZE, 'DTT1_requires_512_bytes')
    magic, protocol, size, code, flags, epoch, seq, sent, session, world, wepoch, status, hz, rate = HEADER.unpack_from(data)
    require((magic, protocol, size, code) == (b'DTT1', 1, SIZE, 14), 'unsupported_DTT1_protocol_or_build')
    require(not any(data[84:128]) and not flags & ~127, 'unknown_header_reserved_bits')
    require(epoch >= 0 and seq > 0 and any(session), 'invalid_session_or_sequence')
    require(math.isfinite(sent) and sent >= 0 and hz == 60 and math.isfinite(rate) and rate >= 0,
            'invalid_send_time_or_rate')
    require(status <= 6 and bool(flags & 2) == (status == 4), 'world_status_mismatch')
    require(not flags & 2 or any(world), 'confirmed_world_without_id')
    ready = flags == 119
    arms = {}
    for side, offset in zip(SIDES, (128, 320)):
        (wire_side, role_valid, valid, clutch_valid, pressed, index, device, source_seq, pose_seq,
         read, pos_time, rot_time, complete, px, py, pz, qx, qy, qz, qw, tracking, tracked,
         controller, clutch_seq, clutch_time, role_time, generation, raw_role, raw_serial) = ARM.unpack_from(data, offset)
        require(wire_side == SIDES.index(side) and all(v in (0, 1) for v in (role_valid, valid, clutch_valid, pressed)),
                'invalid_arm_flags_or_slot')
        require(not any(data[offset+5:offset+8]), 'unknown_arm_reserved_bits')
        require(-1 <= index <= 4 and device >= -1 and controller >= -1 and tracking >= 0, 'invalid_device_fields')
        values = (read, pos_time, rot_time, complete, px, py, pz, qx, qy, qz, qw, tracked, clutch_time, role_time)
        require(all(math.isfinite(v) for v in values), 'nonfinite_arm_value')
        require(0 <= read <= sent and all(v == -1 or 0 <= v <= read for v in (pos_time, rot_time, complete)),
                'invalid_pose_observation_time')
        require(0 <= clutch_time <= sent and (role_time == -1 or 0 <= role_time <= sent), 'invalid_input_time')
        role, serial = canonical_text(raw_role), canonical_text(raw_serial)
        if role_valid:
            require(index >= 0 and device >= 0 and generation > 0 and wrist_role(role) == side
                    and 0 <= sent-role_time <= 1.5, 'invalid_or_stale_system_wrist_role')
        pose_age = sent - min(read, pos_time, rot_time, complete)
        q = (qx, qy, qz, qw)
        if valid:
            require(ready and role_valid and pose_seq > 0 and source_seq > 0
                    and tracking & 3 == 3 and tracked > .5, 'invalid_valid_pose_context')
            require(0 <= pose_age <= max_source_age_s, 'expired_pose_observation')
            norm2 = sum(v*v for v in q)
            require(.99 <= norm2 <= 1.01, 'nonunit_orientation')
            # Wire contract tolerance differs from the math core; normalize only
            # after validating against the explicit wire norm bounds.
            q = tuple(v/math.sqrt(norm2) for v in q)
        require(not pressed or clutch_valid, 'invalid_pressed_request')
        require(not clutch_valid or valid and controller >= 0 and clutch_seq > 0
                and 0 <= sent-clutch_time <= max_source_age_s, 'invalid_clutch_observation')
        arms[side] = ArmSample(side, bool(role_valid), bool(valid), bool(clutch_valid), bool(pressed),
            index, device, source_seq, pose_seq, read, pos_time, rot_time, complete,
            Pose((px, py, pz), q), controller, clutch_seq, clutch_time, role_time, generation, role, serial,
            pose_age, sent-clutch_time)
    left, right = (arms[s] for s in SIDES)
    if left.role_valid and right.role_valid:
        require(left.tracker_index != right.tracker_index and left.device_id != right.device_id, 'same_tracker_for_both_arms')
    if left.clutch_valid and right.clutch_valid:
        require(left.controller_id == right.controller_id, 'different_left_clutch_controllers')
    return DualPacket(seq, sent, (session.hex(), world.hex(), wepoch, epoch), ready, arms)
