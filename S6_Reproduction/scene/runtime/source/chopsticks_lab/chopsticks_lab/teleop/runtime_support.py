"""Pure scheduling contracts for the simulation runner, with no device imports."""

from dataclasses import dataclass
import math
import json
from pathlib import Path


@dataclass(frozen=True)
class CameraSchedule:
    """A camera sample always follows an exact physics tick and fresh render.

    Frequencies describe simulation time, not measured wall-clock camera FPS.
    Requiring an integer divisor avoids inventing fractional exposures or using
    a repeated old image to fill a nominal-rate dataset.
    """

    physics_dt: float
    rate_hz: float = 30.0
    width: int = 848
    height: int = 480
    warmup_steps: int = 120

    def __post_init__(self):
        for name in ("physics_dt", "rate_hz"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        ratio = 1.0 / (self.physics_dt * self.rate_hz)
        if not 1.0 <= self.rate_hz <= 60.0 or ratio < 1 or abs(ratio-round(ratio)) > 1e-8:
            raise ValueError("camera rate must be 1..60 Hz and exactly divide the physics rate")
        for name in ("width", "height"):
            value = getattr(self, name)
            if type(value) is not int or not 64 <= value <= 1920:
                raise ValueError(f"{name} must be an integer in [64,1920]")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")

    @property
    def stride(self):
        return round(1.0 / (self.physics_dt * self.rate_hz))

    def due(self, completed_physics_steps: int) -> bool:
        return completed_physics_steps > self.warmup_steps and completed_physics_steps % self.stride == 0

    def expected_frames(self, completed_physics_steps: int) -> int:
        return max(0, completed_physics_steps // self.stride - self.warmup_steps // self.stride)


def episode_data_origin(input_mode: str) -> str:
    """Never infer real input provenance merely from a socket or replay file."""

    if input_mode == "synthetic":
        return "synthetic"
    if input_mode in ("udp", "replay"):
        return "mixed"
    if input_mode == "hold":
        return "simulation"
    raise ValueError("unsupported input mode")


def clutch_required(input_mode: str, *, require=False, legacy_toggle=False) -> bool:
    if require and legacy_toggle:
        raise ValueError("required clutch and legacy toggle are mutually exclusive")
    if input_mode not in ("hold", "synthetic", "replay", "udp"):
        raise ValueError("unsupported input mode")
    return bool(require or (input_mode == "udp" and not legacy_toggle))


PHYSICAL_KEY_MAP = {"F8": "C", "F9": "PAUSE", "F10": "REANCHOR_HELD", "F12": "Q"}


def normalize_keyboard_input(value):
    """Carb may expose KeyboardEvent.input as text or an enum with .name.

    Only exact function-key names are bound. Text-entry keys C/R/Q/SPACE,
    localized text, prefixes and case-folded lookalikes are never commands.
    An invalid API representation is an error, not a silent dropped callback.
    """
    name = value if isinstance(value, str) else getattr(value, "name", None)
    if not isinstance(name, str):
        raise ValueError("keyboard input must be a string or named enum")
    return (name, PHYSICAL_KEY_MAP[name]) if name in PHYSICAL_KEY_MAP else None


def decode_keyboard_event(key_input, event_type, *, press_type, release_type):
    """Return physical key, canonical command key and edge; ignore repeats."""
    key = normalize_keyboard_input(key_input)
    if key is None:
        return None
    physical, canonical = key
    if event_type == press_type:
        return physical, canonical, "press"
    if physical == "F8" and event_type == release_type:
        return physical, canonical, "release"
    return None


@dataclass
class ClutchGate:
    """Local keyboard gate; no packet or network callback can call it implicitly.

    C requires a fresh press edge: a held/repeated key never rearms a fault.
    SPACE can always pause but never arms while C is held or clutch is required.
    R only reanchors an already armed hold in required-clutch mode.
    """

    required: bool = False
    held: bool = False

    def cancel(self):
        self.held = False

    def command(self, key: str, edge: str, *, armed: bool, ready: bool) -> str:
        if edge not in ("press", "release"):
            return "ignore"
        if key == "C":
            if edge == "release":
                self.held = False
                return "pause"
            if self.held:
                return "ignore"
            self.held = True
            return "arm" if ready else "ignore"
        if edge != "press":
            return "ignore"
        # Physical F9/F10 never inherit legacy character-key toggle behavior.
        if key == "PAUSE":
            return "pause"
        if key == "REANCHOR_HELD":
            return "reanchor" if ready and armed and self.held else "ignore"
        if key == "Q":
            return "quit"
        if key == "SPACE":
            if armed:
                return "pause"
            return "arm" if ready and not self.required and not self.held else "ignore"
        if key == "R":
            if not ready or ((self.required or self.held) and not (self.held and armed)):
                return "ignore"
            return "reanchor"
        return "ignore"


def load_operator_events(path, *, max_bytes=65536, max_events=1000):
    """Parse bounded explicit OFFLINE synthetic keyboard fixtures, never code.

    Packet controls remain separately restricted to pause/reset. This format
    must never be accepted by a live UDP entrypoint.
    """

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate operator field {key}")
            result[key] = value
        return result

    with Path(path).open("rb") as stream:
        raw = stream.read(max_bytes+1)
    if len(raw) > max_bytes:
        raise ValueError("operator events exceeds byte limit")
    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {"schema", "data_origin", "events"} or (
        data["schema"] != "chopsticks.sim_operator_events.v1" or data["data_origin"] != "synthetic"
    ):
        raise ValueError("operator fixture requires exact schema and synthetic data_origin")
    events = data["events"]
    if not isinstance(events, list) or not 1 <= len(events) <= max_events:
        raise ValueError("operator events requires a bounded nonempty list")
    previous = -1
    for event in events:
        if not isinstance(event, dict) or set(event) != {"step", "key", "edge"}:
            raise ValueError("operator event requires step/key/edge only")
        step = event["step"]
        if type(step) is not int or not previous <= step < 10_000_000 or step < 0:
            raise ValueError("operator steps must be nonnegative ordered integers")
        if event["key"] not in ("C", "SPACE", "R", "Q") or event["edge"] not in ("press", "release"):
            raise ValueError("unsupported operator key or edge")
        previous = step
    return events


def cleanup_owned_resources(actions):
    """Attempt every bounded cleanup even when a prior resource close failed."""
    failures = []
    for label, action in actions:
        try:
            action()
        except Exception as exc:
            failures.append((label, exc))
    if failures:
        detail = "; ".join(f"{label}: {type(exc).__name__}: {exc}" for label, exc in failures)
        raise RuntimeError("owned resource cleanup failed: " + detail) from failures[0][1]
