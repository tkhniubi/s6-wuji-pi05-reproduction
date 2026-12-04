"""Load and validate the first-stage workcell geometry description.

This module deliberately uses only the Python standard library. It can therefore
be checked without launching Kit or importing any simulator modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "workcell" / "placeholder_geometry.json"

ALLOWED_SHAPES = frozenset({"cuboid", "cylinder", "capsule"})
REQUIRED_PRIM_PATHS = frozenset(
    {
        "/World/Workcell/Floor",
        "/World/Workcell/Table/Top",
        "/World/Workcell/TianjiPlaceholder/Column",
        "/World/Workcell/TianjiPlaceholder/LeftArmEnvelope",
        "/World/Workcell/TianjiPlaceholder/RightArmEnvelope",
        "/World/Workcell/RightToolPlaceholder/StructuralAdapter",
        "/World/Workcell/RightToolPlaceholder/WujiPalm",
        "/World/Workcell/RightToolPlaceholder/D405Body",
        "/World/Workcell/GlobalCameraPlaceholder/CameraBody",
        "/World/Workcell/Task/ChopstickA",
        "/World/Workcell/Task/ChopstickB",
        "/World/Workcell/Task/DynamicCube",
        "/World/Workcell/Task/DynamicCapsule",
    }
)


class WorkcellConfigError(ValueError):
    """Raised when a placeholder workcell configuration is unsafe or malformed."""


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkcellConfigError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise WorkcellConfigError(f"{field} must be finite")
    return result


def _vector(value: Any, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise WorkcellConfigError(f"{field} must contain {length} numbers")
    return tuple(_finite_number(item, f"{field}[{index}]") for index, item in enumerate(value))


def _positive_vector(value: Any, length: int, field: str) -> tuple[float, ...]:
    result = _vector(value, length, field)
    if any(item <= 0.0 for item in result):
        raise WorkcellConfigError(f"{field} values must be positive")
    return result


def _color(value: Any, field: str) -> tuple[float, float, float]:
    result = _vector(value, 3, field)
    if any(item < 0.0 or item > 1.0 for item in result):
        raise WorkcellConfigError(f"{field} values must be in [0, 1]")
    return result  # type: ignore[return-value]


def _orientation(value: Any, field: str) -> tuple[float, float, float, float]:
    if value is None:
        return (1.0, 0.0, 0.0, 0.0)
    result = _vector(value, 4, field)
    norm = math.sqrt(sum(item * item for item in result))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1.0e-5):
        raise WorkcellConfigError(f"{field} must be a normalized wxyz quaternion; norm={norm:.9f}")
    return result  # type: ignore[return-value]


def _prim_path(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.startswith("/World/Workcell/"):
        raise WorkcellConfigError(f"{field} must be below /World/Workcell")
    if "//" in value or value.endswith("/"):
        raise WorkcellConfigError(f"{field} is not a normalized absolute prim path")
    return value


@dataclass(frozen=True)
class PrimitiveSpec:
    """Validated primitive description in SI units."""

    path: str
    shape: str
    translation: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    color: tuple[float, float, float]
    size: tuple[float, float, float] | None = None
    radius: float | None = None
    height: float | None = None
    name: str | None = None
    mass: float | None = None


@dataclass(frozen=True)
class WorkcellConfig:
    """Validated, explicitly non-production placeholder configuration."""

    source_path: Path
    source_label: str
    physics_dt: float
    viewer_eye: tuple[float, float, float]
    viewer_target: tuple[float, float, float]
    static_primitives: tuple[PrimitiveSpec, ...]
    dynamic_objects: tuple[PrimitiveSpec, ...]

    @property
    def all_prim_paths(self) -> tuple[str, ...]:
        return tuple(item.path for item in (*self.static_primitives, *self.dynamic_objects))

    def primitive_by_path(self, path: str) -> PrimitiveSpec:
        for item in (*self.static_primitives, *self.dynamic_objects):
            if item.path == path:
                return item
        raise KeyError(path)


def _parse_primitive(raw: Any, field: str, *, dynamic: bool) -> PrimitiveSpec:
    if not isinstance(raw, Mapping):
        raise WorkcellConfigError(f"{field} must be an object")

    path = _prim_path(raw.get("path"), f"{field}.path")
    shape = raw.get("shape")
    if shape not in ALLOWED_SHAPES:
        raise WorkcellConfigError(f"{field}.shape must be one of {sorted(ALLOWED_SHAPES)}")

    size = None
    radius = None
    height = None
    if shape == "cuboid":
        size = _positive_vector(raw.get("size"), 3, f"{field}.size")
    else:
        radius = _finite_number(raw.get("radius"), f"{field}.radius")
        height = _finite_number(raw.get("height"), f"{field}.height")
        if radius <= 0.0 or height <= 0.0:
            raise WorkcellConfigError(f"{field} radius and height must be positive")

    name = raw.get("name")
    mass = raw.get("mass")
    if dynamic:
        if not isinstance(name, str) or not name.isidentifier():
            raise WorkcellConfigError(f"{field}.name must be a valid identifier")
        mass = _finite_number(mass, f"{field}.mass")
        if mass <= 0.0:
            raise WorkcellConfigError(f"{field}.mass must be positive")
    elif name is not None or mass is not None:
        raise WorkcellConfigError(f"{field} is static and may not define name or mass")

    return PrimitiveSpec(
        path=path,
        shape=str(shape),
        translation=_vector(raw.get("translation"), 3, f"{field}.translation"),  # type: ignore[arg-type]
        orientation=_orientation(raw.get("orientation"), f"{field}.orientation"),
        color=_color(raw.get("color"), f"{field}.color"),
        size=size,  # type: ignore[arg-type]
        radius=radius,
        height=height,
        name=name,
        mass=mass,
    )


def parse_workcell_config(raw: Any, *, source_path: Path) -> WorkcellConfig:
    """Validate a decoded JSON object and return an immutable configuration."""

    if not isinstance(raw, Mapping):
        raise WorkcellConfigError("configuration root must be an object")
    if raw.get("schema_version") != 1:
        raise WorkcellConfigError("schema_version must be 1")
    if raw.get("units") != "m":
        raise WorkcellConfigError("placeholder geometry must use metres")
    if raw.get("calibration_status") != "placeholder":
        raise WorkcellConfigError("calibration_status must remain 'placeholder' in this phase")
    if raw.get("usable_for_training") is not False:
        raise WorkcellConfigError("placeholder geometry must not be marked usable_for_training")
    if raw.get("usable_for_robot_safety") is not False:
        raise WorkcellConfigError("placeholder geometry must not be marked usable_for_robot_safety")

    source_label = raw.get("source")
    if not isinstance(source_label, str) or not source_label:
        raise WorkcellConfigError("source must be a non-empty string")

    physics_dt = _finite_number(raw.get("physics_dt"), "physics_dt")
    if physics_dt <= 0.0 or physics_dt > 0.1:
        raise WorkcellConfigError("physics_dt must be in (0, 0.1]")

    viewer = raw.get("viewer")
    if not isinstance(viewer, Mapping):
        raise WorkcellConfigError("viewer must be an object")
    viewer_eye = _vector(viewer.get("eye"), 3, "viewer.eye")
    viewer_target = _vector(viewer.get("target"), 3, "viewer.target")
    if viewer_eye == viewer_target:
        raise WorkcellConfigError("viewer.eye and viewer.target must differ")

    static_raw = raw.get("static_primitives")
    dynamic_raw = raw.get("dynamic_objects")
    if not isinstance(static_raw, list) or not static_raw:
        raise WorkcellConfigError("static_primitives must be a non-empty list")
    if not isinstance(dynamic_raw, list) or not dynamic_raw:
        raise WorkcellConfigError("dynamic_objects must be a non-empty list")

    static_primitives = tuple(
        _parse_primitive(item, f"static_primitives[{index}]", dynamic=False)
        for index, item in enumerate(static_raw)
    )
    dynamic_objects = tuple(
        _parse_primitive(item, f"dynamic_objects[{index}]", dynamic=True)
        for index, item in enumerate(dynamic_raw)
    )

    paths = [item.path for item in (*static_primitives, *dynamic_objects)]
    if len(paths) != len(set(paths)):
        raise WorkcellConfigError("all prim paths must be unique")
    dynamic_names = [item.name for item in dynamic_objects]
    if len(dynamic_names) != len(set(dynamic_names)):
        raise WorkcellConfigError("dynamic object names must be unique")
    missing_paths = REQUIRED_PRIM_PATHS - set(paths)
    if missing_paths:
        raise WorkcellConfigError(f"required placeholder prims are missing: {sorted(missing_paths)}")

    return WorkcellConfig(
        source_path=source_path,
        source_label=source_label,
        physics_dt=physics_dt,
        viewer_eye=viewer_eye,  # type: ignore[arg-type]
        viewer_target=viewer_target,  # type: ignore[arg-type]
        static_primitives=static_primitives,
        dynamic_objects=dynamic_objects,
    )


def load_workcell_config(path: str | Path | None = None) -> WorkcellConfig:
    """Load the project placeholder JSON without contacting external services."""

    source_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    source_path = source_path.resolve()
    if not source_path.is_file():
        raise WorkcellConfigError(f"configuration file does not exist: {source_path}")
    try:
        with source_path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except json.JSONDecodeError as exc:
        raise WorkcellConfigError(f"invalid JSON in {source_path}: {exc}") from exc
    return parse_workcell_config(raw, source_path=source_path)

