"""Labelled synthetic fixtures using exactly the 044 wire and glove schemas."""
import json
import math
from .input import GLOVES, SCHEMA, joint_names
from .glove_config import SDK_VERSION, BINDING_SHA256
from .tracker044.dual_protocol import HEADER, ARM


def tracker_wire(seq, now, *, left=False, right=False, delta_left=(0., 0., 0.),
                 delta_right=(0., 0., 0.), rotation_left=(0., 0., 0., 1.),
                 rotation_right=(0., 0., 0., 1.), valid=True, generation=1, world=2):
    data = bytearray(512)
    HEADER.pack_into(data, 0, b'DTT1', 1, 512, 14, 119, 1, seq, now,
                     (1).to_bytes(16, 'big'), world.to_bytes(16, 'big'), 1, 4, 60., 60.)
    for i, offset in enumerate((128, 320)):
        pose = ((0., .4, 1.), (0., -.4, 1.))[i]
        delta = (delta_left, delta_right)[i]
        pose = tuple(x+y for x, y in zip(pose, delta))
        ARM.pack_into(data, offset, i, 1, valid, valid, (left, right)[i] if valid else False,
                      (1, 0)[i], 101-i, seq, seq, now, now, now, now,
                      *pose, *(rotation_left, rotation_right)[i], 3, 1., 200, seq, now, now, generation,
                      ('Left Wrist', 'Right Wrist')[i].encode(), b'synthetic-slot')
    return bytes(data)


def glove_wire(side, seq, now, closure=0., session="synthetic"):
    names = joint_names(side)
    q = [closure*.4 if "thumb" in n and "abd" not in n else
         closure*.7 if "abd" not in n else 0. for n in names]
    return json.dumps({"schema": SCHEMA, "side": side, "session": session, "seq": seq,
        "glove_sn": GLOVES[side], "synthetic": True, "sdk_version": SDK_VERSION,
        "binding_sha256": BINDING_SHA256,
        "frame_id": side[0]+"_wrist", "joint_names": names, "positions_rad": q,
        "source_monotonic_s": now, "confidence_min": 1.}).encode()
