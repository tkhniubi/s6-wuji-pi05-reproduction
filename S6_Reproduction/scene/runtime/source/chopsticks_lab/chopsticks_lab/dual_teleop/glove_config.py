"""Explicit simulation glove bindings; no device discovery or SDK side effects."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BINDING_PATH = ROOT/'configs/teleop/dual_glove_bindings.json'
REVIEWED_SDK_VERSIONS = ('2026.10.12',)


def load_bindings(path=BINDING_PATH):
    value = json.loads(Path(path).read_text())
    if (not isinstance(value, dict) or value.get('schema') != 'dual_glove_bindings.v1'
            or value.get('scope') != 'SIMULATION_INPUT_ONLY'
            or value.get('sdk_version') not in REVIEWED_SDK_VERSIONS):
        raise ValueError('unreviewed simulation glove configuration or SDK')
    gloves = value.get('gloves', {})
    if not isinstance(gloves, dict) or set(gloves) != {'left', 'right'}:
        raise ValueError('explicit left and right glove bindings required')
    for side, item in gloves.items():
        if not isinstance(item, dict):
            raise ValueError('invalid human glove identity: '+side)
        sn = item.get('serial')
        if (item.get('side') != side or not isinstance(sn, str)
                or not 8 <= len(sn) <= 32 or not sn.startswith('WG')
                or not sn.isascii() or not sn.isalnum()
                or not isinstance(item.get('firmware'), str) or not item['firmware']):
            raise ValueError('invalid human glove identity: '+side)
    if gloves['left']['serial'] == gloves['right']['serial']:
        raise ValueError('one glove cannot occupy both side bindings')
    return value


def binding_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


BINDINGS = load_bindings()
GLOVES = {s: value['serial'] for s, value in BINDINGS['gloves'].items()}
SDK_VERSION = BINDINGS['sdk_version']
BINDING_SHA256 = binding_digest(BINDINGS)


def verify_identity(side, serial, reported_side, firmware):
    expected = BINDINGS['gloves'][side]
    if (serial != expected['serial'] or reported_side != side
            or firmware != expected['firmware']):
        raise ValueError('glove serial/side/firmware differs from reviewed binding: '+side)


def binding_metadata():
    return dict(path=str(BINDING_PATH), sha256=BINDING_SHA256,
                sdk_version=SDK_VERSION, devices=BINDINGS['gloves'])
