"""Strict, simulator-independent contract for the composite preview scene.

The checked-in configuration is deliberately a *preview* contract.  It may
place locked real asset geometry in one stage, but it must never promote the
unmeasured Tianji--Wuji--D405 transforms to verified calibration data.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "scenes" / "composite_preview_v0.json"

EXPECTED_TIANJI_ROOT_POSITION = (-0.35, 0.0, 1.202988386)
EXPECTED_TIANJI_ROOT_RPY = (0.0, 0.0, math.pi / 2.0)
EXPECTED_TIANJI_ROOT_QUATERNION = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
EXPECTED_ADAPTER_LENGTH = 0.018
EXPECTED_ADAPTER_CENTER = (0.0, -0.009, 0.0)
EXPECTED_EE_TO_R_MOUNT_POSITION = (0.0, -0.018, 0.0)
EXPECTED_EE_TO_R_MOUNT_RPY = (math.pi / 2.0, 0.0, math.pi)
EXPECTED_EE_TO_R_MOUNT_QUATERNION = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
# Wuji r_mount: +X is thumb-side, -Y is dorsal/logo-side, -Z is fingers.
# Restore the user's first layout, not a calibrated or task-optimal pose.
# Camera optical origin in r_mount is (+0.060, +0.050, -0.027) metres.
EXPECTED_EE_TO_D405_MOUNT_POSITION = (-0.06, -0.045, 0.05)
EXPECTED_EE_TO_D405_MOUNT_RPY = (math.pi / 2.0, 0.0, math.radians(-50.0))
EXPECTED_EE_TO_D405_MOUNT_QUATERNION = (
    0.6408563820557885,
    0.6408563820557884,
    -0.2988362387301198,
    -0.29883623873011983,
)
EXPECTED_D405_MOUNT_TO_OPTICAL_POSITION = (0.0, 0.0, 0.0)
EXPECTED_D405_MOUNT_TO_OPTICAL_RPY = (-math.pi / 2.0, 0.0, -math.pi / 2.0)
EXPECTED_D405_MOUNT_TO_OPTICAL_QUATERNION = (0.5, -0.5, 0.5, -0.5)
EXPECTED_TABLE_CENTER = (-0.35, 0.65, 0.72)
EXPECTED_TABLE_SIZE = (1.20, 0.80, 0.04)
EXPECTED_CAMERA_BRACKET_COLOR = (0.18, 0.20, 0.22)
EXPECTED_CAMERA_BRACKET_SEGMENTS = {
    "VerticalUp": ((0.06, 0.014, 0.014), (-0.03, -0.009, 0.0)),
    "LateralOut": ((0.014, 0.014, 0.05), (-0.06, -0.009, 0.025)),
    "ForwardStub": ((0.014, 0.036, 0.014), (-0.06, -0.027, 0.05)),
}

REQUIRED_WORKCELL_PATHS = frozenset(
    {
        "/World/Workcell/Floor",
        "/World/Workcell/Table/Top",
        "/World/Workcell/Table/LegFrontLeft",
        "/World/Workcell/Table/LegFrontRight",
        "/World/Workcell/Table/LegRearLeft",
        "/World/Workcell/Table/LegRearRight",
        "/World/Workcell/Task/ChopstickA",
        "/World/Workcell/Task/ChopstickB",
        "/World/Workcell/Task/DynamicCube",
        "/World/Workcell/Task/DynamicCapsule",
    }
)
FORBIDDEN_PLACEHOLDER_PATH_PARTS = ("TianjiPlaceholder", "RightToolPlaceholder")
ALLOWED_SHAPES = frozenset({"cuboid", "cylinder", "capsule"})
BLOCKED_AUTHORITY_FRAME_NAMES = frozenset(
    {"adapter", "r_mount", "d405_mount", "d405_color_optical_frame"}
)


class CompositeConfigError(ValueError):
    """Raised when a composite preview configuration fails closed."""


@dataclass(frozen=True)
class TransformSpec:
    """An explicitly sourced transform in SI units."""

    parent: str
    child: str
    translation_m: tuple[float, float, float]
    rpy_rad: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    status: str
    provenance: str


@dataclass(frozen=True)
class PrimitiveSpec:
    """A primitive copied from the uncalibrated phase-one workcell."""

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
class CompositeAssets:
    """Resolved local inputs used by the preview."""

    tianji_usd: Path
    tianji_default_prim: str
    tianji_source_lock: Path
    tianji_source_repository: str
    tianji_source_commit: str
    wuji_usd: Path
    wuji_default_prim: str
    d405_source_visual_mesh: Path
    d405_mechanical_cad: Path
    d405_visual_usd: Path
    d405_default_prim: str

    @property
    def required_paths(self) -> tuple[Path, ...]:
        return (
            self.tianji_usd,
            self.tianji_source_lock,
            self.wuji_usd,
            self.d405_source_visual_mesh,
            self.d405_mechanical_cad,
            self.d405_visual_usd,
        )


@dataclass(frozen=True)
class AdapterProxy:
    """Non-manufacturing cylindrical envelope for the concept adapter."""

    radius_m: float
    axial_length_m: float
    center_in_ee_m: tuple[float, float, float]


@dataclass(frozen=True)
class CameraBracketSegment:
    """One visual-only cuboid in the provisional D405 bracket."""

    name: str
    size_m: tuple[float, float, float]
    center_in_ee_m: tuple[float, float, float]


@dataclass(frozen=True)
class CameraBracketProxy:
    """Orthogonal visual proxy joining the adapter envelope to D405."""

    frame: str
    color: tuple[float, float, float]
    status: str
    source: str
    segments: tuple[CameraBracketSegment, ...]


@dataclass(frozen=True)
class IdentityStatus:
    """Evidence boundary for the selected robot and hand revisions."""

    tianji_selected_repository_assembly: str
    tianji_selection_status: str
    tianji_user_reported_product_model: str
    tianji_user_reported_serial: str
    tianji_historical_read_only_robot_name: str
    tianji_physical_model_from_serial_confirmed: bool
    wuji_candidate_revision: str
    wuji_physical_revision_reported_by_user: str
    wuji_physical_revision_code_from_photo: str
    wuji_revision_evidence_status: str
    wuji_physical_revision_independently_verified: bool
    wuji_attachment_revision_status: str


@dataclass(frozen=True)
class CompositePreviewConfig:
    """Validated composition-only scene contract."""

    source_path: Path
    scene_id: str
    identity_status: IdentityStatus
    assets: CompositeAssets
    transforms: Mapping[str, TransformSpec]
    adapter_proxy: AdapterProxy
    camera_bracket_proxy: CameraBracketProxy
    static_primitives: tuple[PrimitiveSpec, ...]
    dynamic_objects: tuple[PrimitiveSpec, ...]
    preview_only: bool
    usable_for_training: bool
    usable_for_robot_safety: bool

    @property
    def all_prim_paths(self) -> tuple[str, ...]:
        return tuple(item.path for item in (*self.static_primitives, *self.dynamic_objects))


def _exact_keys(raw: Mapping[str, Any], expected: set[str], field: str) -> None:
    actual = set(raw)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise CompositeConfigError(f"{field} keys changed; missing={missing}, extra={extra}")


def _reject_null_and_nonfinite(value: Any, field: str = "configuration") -> None:
    if value is None:
        raise CompositeConfigError(f"{field} may not be null")
    if isinstance(value, float) and not math.isfinite(value):
        raise CompositeConfigError(f"{field} must be finite")
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise CompositeConfigError(f"{field} contains a non-string key")
            _reject_null_and_nonfinite(child, f"{field}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_null_and_nonfinite(child, f"{field}[{index}]")


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CompositeConfigError(f"{field} must be an object")
    return value


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CompositeConfigError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise CompositeConfigError(f"{field} must be finite")
    return result


def _vector(value: Any, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise CompositeConfigError(f"{field} must contain {length} finite numbers")
    return tuple(_finite_number(item, f"{field}[{index}]") for index, item in enumerate(value))


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CompositeConfigError(f"{field} must be a non-empty string")
    return value


def _close_vector(
    actual: tuple[float, ...], expected: tuple[float, ...], *, tolerance: float = 1.0e-9
) -> bool:
    return len(actual) == len(expected) and all(
        math.isclose(value, reference, rel_tol=0.0, abs_tol=tolerance)
        for value, reference in zip(actual, expected)
    )


def _rpy_to_quaternion(rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _parse_transform(value: Any, field: str) -> TransformSpec:
    raw = _mapping(value, field)
    _exact_keys(
        raw,
        {"parent", "child", "translation_m", "rpy_rad", "quaternion_wxyz", "status", "provenance"},
        field,
    )
    translation = _vector(raw["translation_m"], 3, f"{field}.translation_m")
    rpy = _vector(raw["rpy_rad"], 3, f"{field}.rpy_rad")
    quaternion = _vector(raw["quaternion_wxyz"], 4, f"{field}.quaternion_wxyz")
    norm = math.sqrt(sum(item * item for item in quaternion))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1.0e-7):
        raise CompositeConfigError(f"{field}.quaternion_wxyz must be normalized; norm={norm:.12f}")
    expected_quaternion = _rpy_to_quaternion(rpy)  # type: ignore[arg-type]
    same_sign = _close_vector(quaternion, expected_quaternion, tolerance=1.0e-7)
    opposite_sign = _close_vector(quaternion, tuple(-item for item in expected_quaternion), tolerance=1.0e-7)
    if not (same_sign or opposite_sign):
        raise CompositeConfigError(f"{field} rpy_rad and quaternion_wxyz disagree")
    return TransformSpec(
        parent=_string(raw["parent"], f"{field}.parent"),
        child=_string(raw["child"], f"{field}.child"),
        translation_m=translation,  # type: ignore[arg-type]
        rpy_rad=rpy,  # type: ignore[arg-type]
        quaternion_wxyz=quaternion,  # type: ignore[arg-type]
        status=_string(raw["status"], f"{field}.status"),
        provenance=_string(raw["provenance"], f"{field}.provenance"),
    )


def _project_path(value: Any, field: str) -> Path:
    text = _string(value, field)
    candidate = Path(text)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise CompositeConfigError(f"{field} must be a project-relative path without '..'")
    resolved = (PROJECT_ROOT / candidate).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise CompositeConfigError(f"{field} escapes the project root") from exc
    return resolved


def _absolute_prim_path(value: Any, field: str) -> str:
    result = _string(value, field)
    if not result.startswith("/") or result.endswith("/") or "//" in result:
        raise CompositeConfigError(f"{field} must be a normalized absolute prim path")
    return result


def _parse_assets(value: Any) -> CompositeAssets:
    raw = _mapping(value, "assets")
    _exact_keys(raw, {"tianji", "wuji", "d405"}, "assets")
    tianji = _mapping(raw["tianji"], "assets.tianji")
    wuji = _mapping(raw["wuji"], "assets.wuji")
    d405 = _mapping(raw["d405"], "assets.d405")
    _exact_keys(
        tianji,
        {"path", "expected_default_prim", "source_lock", "source_repository", "source_commit", "mode"},
        "assets.tianji",
    )
    _exact_keys(wuji, {"path", "expected_default_prim", "mode"}, "assets.wuji")
    _exact_keys(
        d405,
        {"source_visual_mesh_path", "mechanical_cad_path", "visual_usd_path", "expected_default_prim", "mode"},
        "assets.d405",
    )
    if tianji["mode"] != "ACTIVE_FIXED_BASE_ARTICULATION":
        raise CompositeConfigError("assets.tianji.mode must retain the sole active articulation")
    if tianji["source_repository"] != "http://gitlab.dmrobot.com/track.yao/ros2_ws_tianji.git":
        raise CompositeConfigError("assets.tianji.source_repository changed")
    if tianji["source_commit"] != "399f69dab5fcfbe89199cefe3237be7fcb7c434d":
        raise CompositeConfigError("assets.tianji.source_commit changed")
    if wuji["mode"] != "REAL_GEOMETRY_RENDER_ONLY_PHYSICS_STRIPPED":
        raise CompositeConfigError("assets.wuji.mode must remain a physics-stripped visual preview")
    if d405["mode"] != "OFFICIAL_REALSENSE_ROS_MESH_DERIVED_VISUAL_ONLY":
        raise CompositeConfigError("assets.d405.mode must remain visual-only")
    return CompositeAssets(
        tianji_usd=_project_path(tianji["path"], "assets.tianji.path"),
        tianji_default_prim=_absolute_prim_path(
            tianji["expected_default_prim"], "assets.tianji.expected_default_prim"
        ),
        tianji_source_lock=_project_path(tianji["source_lock"], "assets.tianji.source_lock"),
        tianji_source_repository=tianji["source_repository"],
        tianji_source_commit=tianji["source_commit"],
        wuji_usd=_project_path(wuji["path"], "assets.wuji.path"),
        wuji_default_prim=_absolute_prim_path(wuji["expected_default_prim"], "assets.wuji.expected_default_prim"),
        d405_source_visual_mesh=_project_path(
            d405["source_visual_mesh_path"], "assets.d405.source_visual_mesh_path"
        ),
        d405_mechanical_cad=_project_path(
            d405["mechanical_cad_path"], "assets.d405.mechanical_cad_path"
        ),
        d405_visual_usd=_project_path(d405["visual_usd_path"], "assets.d405.visual_usd_path"),
        d405_default_prim=_absolute_prim_path(
            d405["expected_default_prim"], "assets.d405.expected_default_prim"
        ),
    )


def _parse_primitive(value: Any, field: str, *, dynamic: bool) -> PrimitiveSpec:
    raw = _mapping(value, field)
    shape = raw.get("shape")
    if shape not in ALLOWED_SHAPES:
        raise CompositeConfigError(f"{field}.shape must be one of {sorted(ALLOWED_SHAPES)}")
    geometry_keys = {"size"} if shape == "cuboid" else {"radius", "height"}
    expected_keys = {"path", "shape", "translation", "orientation", "color"} | geometry_keys
    if dynamic:
        expected_keys |= {"name", "mass"}
    _exact_keys(raw, expected_keys, field)

    path = _absolute_prim_path(raw["path"], f"{field}.path")
    if not path.startswith("/World/Workcell/"):
        raise CompositeConfigError(f"{field}.path must remain below /World/Workcell")
    if any(part in path for part in FORBIDDEN_PLACEHOLDER_PATH_PARTS):
        raise CompositeConfigError(f"{field}.path may not reintroduce toy robot/tool geometry")

    size = None
    radius = None
    height = None
    if shape == "cuboid":
        size = _vector(raw["size"], 3, f"{field}.size")
        if any(item <= 0.0 for item in size):
            raise CompositeConfigError(f"{field}.size values must be positive")
    else:
        radius = _finite_number(raw["radius"], f"{field}.radius")
        height = _finite_number(raw["height"], f"{field}.height")
        if radius <= 0.0 or height <= 0.0:
            raise CompositeConfigError(f"{field} radius and height must be positive")

    orientation = _vector(raw["orientation"], 4, f"{field}.orientation")
    norm = math.sqrt(sum(item * item for item in orientation))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1.0e-7):
        raise CompositeConfigError(f"{field}.orientation must be a normalized wxyz quaternion")
    color = _vector(raw["color"], 3, f"{field}.color")
    if any(item < 0.0 or item > 1.0 for item in color):
        raise CompositeConfigError(f"{field}.color values must be in [0, 1]")

    name = None
    mass = None
    if dynamic:
        name = _string(raw["name"], f"{field}.name")
        if not name.isidentifier():
            raise CompositeConfigError(f"{field}.name must be a valid identifier")
        mass = _finite_number(raw["mass"], f"{field}.mass")
        if mass <= 0.0:
            raise CompositeConfigError(f"{field}.mass must be positive")

    return PrimitiveSpec(
        path=path,
        shape=shape,
        translation=_vector(raw["translation"], 3, f"{field}.translation"),  # type: ignore[arg-type]
        orientation=orientation,  # type: ignore[arg-type]
        color=color,  # type: ignore[arg-type]
        size=size,  # type: ignore[arg-type]
        radius=radius,
        height=height,
        name=name,
        mass=mass,
    )


def _validate_policy(raw: Mapping[str, Any]) -> IdentityStatus:
    authority = _mapping(raw["authority_policy"], "authority_policy")
    _exact_keys(
        authority,
        {"blocked_frames_file", "policy", "authoritative_mount_transform_available"},
        "authority_policy",
    )
    if authority["policy"] != "PRESERVE_BLOCKED_DO_NOT_PROMOTE":
        raise CompositeConfigError("authority_policy may not promote blocked transforms")
    if authority["authoritative_mount_transform_available"] is not False:
        raise CompositeConfigError("authoritative mount transform must remain unavailable")
    blocked_frames = _project_path(authority["blocked_frames_file"], "authority_policy.blocked_frames_file")
    if blocked_frames != (PROJECT_ROOT / "configs/frames/frames.placeholder.json").resolve():
        raise CompositeConfigError("authority_policy must point at the blocked frame contract")

    identity = _mapping(raw["identity_status"], "identity_status")
    _exact_keys(
        identity,
        {
            "tianji_selected_repository_assembly",
            "tianji_selection_status",
            "tianji_user_reported_product_model",
            "tianji_user_reported_serial",
            "tianji_historical_read_only_robot_name",
            "tianji_physical_model_from_serial_confirmed",
            "wuji_candidate_revision",
            "wuji_physical_revision_reported_by_user",
            "wuji_physical_revision_code_from_photo",
            "wuji_revision_evidence_status",
            "wuji_physical_revision_independently_verified",
            "wuji_attachment_revision_status",
        },
        "identity_status",
    )
    if identity["tianji_selected_repository_assembly"] != "tj_fx_lite_dual_5kg":
        raise CompositeConfigError("selected Tianji repository assembly changed")
    if identity["tianji_selection_status"] != "PREFERRED_CANDIDATE_M6S_LITE_CCS_615":
        raise CompositeConfigError("Tianji selection must remain explicitly a preferred candidate")
    if identity["tianji_user_reported_product_model"] != "CCS":
        raise CompositeConfigError("Tianji user-reported product model changed")
    if identity["tianji_user_reported_serial"] != "REDACTED_FOR_PORTABLE_SCENE":
        raise CompositeConfigError("Tianji user-reported serial changed")
    if identity["tianji_historical_read_only_robot_name"] != "M6S-Lite-CCS-615-B":
        raise CompositeConfigError("Tianji historical read-only robot name changed")
    if identity["tianji_physical_model_from_serial_confirmed"] is not False:
        raise CompositeConfigError("Tianji physical model must remain unconfirmed")
    if identity["wuji_candidate_revision"] != "Beta2":
        raise CompositeConfigError("Wuji preview must remain the locked Beta2 candidate")
    if identity["wuji_physical_revision_reported_by_user"] != "Beta2":
        raise CompositeConfigError("Wuji physical revision must retain the user's Beta2 report")
    if identity["wuji_physical_revision_code_from_photo"] != "A01":
        raise CompositeConfigError("Wuji photo-visible revision code must remain A01")
    if identity["wuji_revision_evidence_status"] != "PHOTO_LABEL_A01_MATCHES_OFFICIAL_BETA2_RULE":
        raise CompositeConfigError("Wuji revision evidence must retain the reviewed photo-label status")
    if identity["wuji_physical_revision_independently_verified"] is not True:
        raise CompositeConfigError("Wuji Beta2 revision must retain the photo-label verification")
    if identity["wuji_attachment_revision_status"] != "PALM_INTERFACE_SHARED_WITH_BETA1_BODY_ASSET_IS_BETA2":
        raise CompositeConfigError("Wuji attachment revision evidence boundary changed")

    physics = _mapping(raw["physics_policy"], "physics_policy")
    _exact_keys(
        physics,
        {"active_articulation", "wuji_physics", "d405_physics", "cross_articulation_joint", "ros_bridge_enabled"},
        "physics_policy",
    )
    if physics["active_articulation"] != "TIANJI_ONLY":
        raise CompositeConfigError("only the Tianji articulation may remain active")
    if physics["wuji_physics"] != "STRIPPED_IN_COMPOSITION_LAYER":
        raise CompositeConfigError("Wuji physics must be stripped in preview composition")
    if physics["d405_physics"] != "VISUAL_ONLY":
        raise CompositeConfigError("D405 preview must remain visual-only")
    if physics["cross_articulation_joint"] is not False:
        raise CompositeConfigError("cross-articulation joints are forbidden in preview mode")
    if physics["ros_bridge_enabled"] is not False:
        raise CompositeConfigError("ROS bridge must remain disabled")

    return IdentityStatus(
        tianji_selected_repository_assembly=identity["tianji_selected_repository_assembly"],
        tianji_selection_status=identity["tianji_selection_status"],
        tianji_user_reported_product_model=identity["tianji_user_reported_product_model"],
        tianji_user_reported_serial=identity["tianji_user_reported_serial"],
        tianji_historical_read_only_robot_name=identity["tianji_historical_read_only_robot_name"],
        tianji_physical_model_from_serial_confirmed=False,
        wuji_candidate_revision=identity["wuji_candidate_revision"],
        wuji_physical_revision_reported_by_user=identity["wuji_physical_revision_reported_by_user"],
        wuji_physical_revision_code_from_photo=identity["wuji_physical_revision_code_from_photo"],
        wuji_revision_evidence_status=identity["wuji_revision_evidence_status"],
        wuji_physical_revision_independently_verified=True,
        wuji_attachment_revision_status=identity["wuji_attachment_revision_status"],
    )


def _validate_blocked_authority_file(path: Path) -> None:
    """Reject a preview if the separately controlled frame file was silently promoted."""

    if not path.is_file():
        raise CompositeConfigError(f"blocked authority frame file does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except (json.JSONDecodeError, ValueError) as exc:
        raise CompositeConfigError(f"invalid blocked authority frame file {path}: {exc}") from exc
    if not isinstance(raw, Mapping) or not isinstance(raw.get("frames"), list):
        raise CompositeConfigError("blocked authority frame file has no frames array")
    by_name: dict[str, Mapping[str, Any]] = {}
    for index, value in enumerate(raw["frames"]):
        frame = _mapping(value, f"blocked authority frames[{index}]")
        name = frame.get("name")
        if isinstance(name, str):
            by_name[name] = frame
    missing = BLOCKED_AUTHORITY_FRAME_NAMES - set(by_name)
    if missing:
        raise CompositeConfigError(f"blocked authority frame file is missing {sorted(missing)}")
    for name in BLOCKED_AUTHORITY_FRAME_NAMES:
        frame = by_name[name]
        status = frame.get("status")
        if not isinstance(status, str) or not status.startswith("blocked_"):
            raise CompositeConfigError(f"authoritative frame {name!r} must remain blocked, got {status!r}")
        if frame.get("translation", "missing") is not None or frame.get("rpy", "missing") is not None:
            raise CompositeConfigError(f"authoritative frame {name!r} must retain null unmeasured transform fields")


def _validate_tianji_source_lock(config: CompositePreviewConfig) -> None:
    """Cross-check the scene's claimed GitLab provenance against its lock."""

    path = config.assets.tianji_source_lock
    try:
        with path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise CompositeConfigError(f"invalid Tianji source lock {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise CompositeConfigError("Tianji source lock must be an object")
    expected = {
        "source_repository": config.assets.tianji_source_repository,
        "source_commit": config.assets.tianji_source_commit,
        "assembly_reference": config.identity_status.tianji_selected_repository_assembly,
        "derived_assembly": "tj_fx_lite_dual_5kg_without_end_effectors",
    }
    changed = {key: raw.get(key) for key, value in expected.items() if raw.get(key) != value}
    if changed:
        raise CompositeConfigError(f"Tianji source lock provenance disagrees with scene: {changed}")


def _parse_camera_bracket_proxy(value: Any) -> CameraBracketProxy:
    raw = _mapping(value, "camera_bracket_proxy")
    _exact_keys(raw, {"frame", "status", "source", "color", "segments"}, "camera_bracket_proxy")
    if raw["frame"] != "ee_link_R":
        raise CompositeConfigError("camera bracket proxy must remain expressed in ee_link_R")
    if raw["status"] != "CONCEPT_NOT_FOR_FABRICATION":
        raise CompositeConfigError("camera bracket proxy must remain not for fabrication")
    expected_source = "restored_v1_visual_proxy_from_adapter_to_thumb_palm_offset_camera_not_manufacturing_CAD"
    if raw["source"] != expected_source:
        raise CompositeConfigError("camera bracket proxy source contract changed")
    color = _vector(raw["color"], 3, "camera_bracket_proxy.color")
    if not _close_vector(color, EXPECTED_CAMERA_BRACKET_COLOR):
        raise CompositeConfigError("camera bracket proxy must retain its uniform dark-gray color")
    segments_raw = raw["segments"]
    if not isinstance(segments_raw, list) or len(segments_raw) != len(EXPECTED_CAMERA_BRACKET_SEGMENTS):
        raise CompositeConfigError("camera bracket proxy must contain exactly three cuboid segments")
    segments: list[CameraBracketSegment] = []
    seen_names: set[str] = set()
    for index, value in enumerate(segments_raw):
        field = f"camera_bracket_proxy.segments[{index}]"
        segment = _mapping(value, field)
        # Exact keys intentionally prohibit physics, collision, mass, and inertia properties.
        _exact_keys(segment, {"name", "shape", "size_m", "center_in_ee_m"}, field)
        name = _string(segment["name"], f"{field}.name")
        if segment["shape"] != "cuboid":
            raise CompositeConfigError(f"{field}.shape must remain cuboid")
        size = _vector(segment["size_m"], 3, f"{field}.size_m")
        center = _vector(segment["center_in_ee_m"], 3, f"{field}.center_in_ee_m")
        if any(item <= 0.0 for item in size):
            raise CompositeConfigError(f"{field}.size_m values must be positive")
        if name not in EXPECTED_CAMERA_BRACKET_SEGMENTS or name in seen_names:
            raise CompositeConfigError(f"{field}.name is missing, duplicated, or unexpected: {name!r}")
        expected_size, expected_center = EXPECTED_CAMERA_BRACKET_SEGMENTS[name]
        if not _close_vector(size, expected_size) or not _close_vector(center, expected_center):
            raise CompositeConfigError(f"{field} geometry changed from the reviewed concept")
        seen_names.add(name)
        segments.append(
            CameraBracketSegment(
                name=name,
                size_m=size,  # type: ignore[arg-type]
                center_in_ee_m=center,  # type: ignore[arg-type]
            )
        )
    if seen_names != set(EXPECTED_CAMERA_BRACKET_SEGMENTS):
        raise CompositeConfigError("camera bracket proxy segment set is incomplete")
    return CameraBracketProxy(
        frame="ee_link_R",
        color=color,  # type: ignore[arg-type]
        status="CONCEPT_NOT_FOR_FABRICATION",
        source=expected_source,
        segments=tuple(segments),
    )


def parse_composite_config(raw_value: Any, *, source_path: Path) -> CompositePreviewConfig:
    """Validate decoded JSON without importing Kit, PhysX, ROS, or vendor SDKs."""

    _reject_null_and_nonfinite(raw_value)
    raw = _mapping(raw_value, "configuration")
    _exact_keys(
        raw,
        {
            "schema_version",
            "scene_id",
            "units",
            "preview_only",
            "usable_for_training",
            "usable_for_robot_safety",
            "authority_policy",
            "identity_status",
            "assets",
            "physics_policy",
            "transforms",
            "adapter_proxy",
            "camera_bracket_proxy",
            "workcell_subset",
        },
        "configuration",
    )
    if raw["schema_version"] != 1:
        raise CompositeConfigError("schema_version must be 1")
    if raw["units"] != "SI":
        raise CompositeConfigError("units must be exactly 'SI'")
    if raw["preview_only"] is not True:
        raise CompositeConfigError("preview_only must remain true")
    if raw["usable_for_training"] is not False:
        raise CompositeConfigError("usable_for_training must remain false")
    if raw["usable_for_robot_safety"] is not False:
        raise CompositeConfigError("usable_for_robot_safety must remain false")

    identity_status = _validate_policy(raw)
    assets = _parse_assets(raw["assets"])

    transforms_raw = _mapping(raw["transforms"], "transforms")
    expected_transform_names = {
        "world_to_tianji",
        "ee_to_adapter_distal_face",
        "ee_to_r_mount",
        "ee_to_d405_mount",
        "d405_mount_to_optical",
    }
    _exact_keys(transforms_raw, expected_transform_names, "transforms")
    transforms = {name: _parse_transform(transforms_raw[name], f"transforms.{name}") for name in transforms_raw}

    world_to_tianji = transforms["world_to_tianji"]
    if (
        (world_to_tianji.parent, world_to_tianji.child) != ("World", "Tianji")
        or world_to_tianji.status != "PROVISIONAL_BBOX_PHOTO_DERIVED"
        or not _close_vector(world_to_tianji.translation_m, EXPECTED_TIANJI_ROOT_POSITION)
        or not _close_vector(world_to_tianji.rpy_rad, EXPECTED_TIANJI_ROOT_RPY)
        or not _close_vector(world_to_tianji.quaternion_wxyz, EXPECTED_TIANJI_ROOT_QUATERNION)
    ):
        raise CompositeConfigError("world_to_tianji must retain the reviewed provisional bbox/photo placement")

    adapter_face = transforms["ee_to_adapter_distal_face"]
    if (
        (adapter_face.parent, adapter_face.child) != ("ee_link_R", "adapter_distal_face")
        or adapter_face.status != "CONCEPT_NOT_VERIFIED"
        or not _close_vector(adapter_face.translation_m, EXPECTED_EE_TO_R_MOUNT_POSITION)
        or not _close_vector(adapter_face.rpy_rad, (0.0, 0.0, 0.0))
        or not _close_vector(adapter_face.quaternion_wxyz, (1.0, 0.0, 0.0, 0.0))
    ):
        raise CompositeConfigError("ee_to_adapter_distal_face must remain the 18 mm concept datum")

    r_mount = transforms["ee_to_r_mount"]
    if (
        (r_mount.parent, r_mount.child) != ("ee_link_R", "r_mount")
        or r_mount.status != "CONCEPT_NOT_VERIFIED"
        or not _close_vector(r_mount.translation_m, EXPECTED_EE_TO_R_MOUNT_POSITION)
        or not _close_vector(r_mount.rpy_rad, EXPECTED_EE_TO_R_MOUNT_RPY)
        or not _close_vector(r_mount.quaternion_wxyz, EXPECTED_EE_TO_R_MOUNT_QUATERNION)
    ):
        raise CompositeConfigError("ee_to_r_mount must retain the reviewed concept transform")

    d405_mount = transforms["ee_to_d405_mount"]
    optical = transforms["d405_mount_to_optical"]
    if (
        (d405_mount.parent, d405_mount.child) != ("ee_link_R", "d405_mount")
        or d405_mount.status != "PROVISIONAL_V1_THUMB_PALM_OFFSET_MOUNT"
        or not _close_vector(d405_mount.translation_m, EXPECTED_EE_TO_D405_MOUNT_POSITION)
        or not _close_vector(d405_mount.rpy_rad, EXPECTED_EE_TO_D405_MOUNT_RPY)
        or not _close_vector(d405_mount.quaternion_wxyz, EXPECTED_EE_TO_D405_MOUNT_QUATERNION)
    ):
        raise CompositeConfigError("D405 mount must retain the requested provisional first-version transform")
    if (
        (optical.parent, optical.child) != ("d405_mount", "d405_optical_frame")
        or optical.status != "PROVISIONAL_CAMERA_CONVENTION_NOT_CALIBRATED"
        or not _close_vector(optical.translation_m, EXPECTED_D405_MOUNT_TO_OPTICAL_POSITION)
        or not _close_vector(optical.rpy_rad, EXPECTED_D405_MOUNT_TO_OPTICAL_RPY)
        or not _close_vector(optical.quaternion_wxyz, EXPECTED_D405_MOUNT_TO_OPTICAL_QUATERNION)
    ):
        raise CompositeConfigError("D405 optical frame must retain the nominal uncalibrated convention")

    adapter_raw = _mapping(raw["adapter_proxy"], "adapter_proxy")
    _exact_keys(
        adapter_raw,
        {"shape", "axis", "radius_m", "axial_length_m", "center_in_ee_m", "status"},
        "adapter_proxy",
    )
    radius = _finite_number(adapter_raw["radius_m"], "adapter_proxy.radius_m")
    length = _finite_number(adapter_raw["axial_length_m"], "adapter_proxy.axial_length_m")
    center = _vector(adapter_raw["center_in_ee_m"], 3, "adapter_proxy.center_in_ee_m")
    if adapter_raw["shape"] != "cylinder" or adapter_raw["axis"] != "Y":
        raise CompositeConfigError("adapter proxy must remain a Y-axis cylinder")
    if radius <= 0.0 or not math.isclose(length, EXPECTED_ADAPTER_LENGTH, rel_tol=0.0, abs_tol=1.0e-12):
        raise CompositeConfigError("adapter proxy must retain positive radius and 18 mm axial length")
    if not _close_vector(center, EXPECTED_ADAPTER_CENTER):
        raise CompositeConfigError("adapter proxy center must be halfway through its 18 mm thickness")
    if adapter_raw["status"] != "CONCEPT_NOT_FOR_FABRICATION":
        raise CompositeConfigError("adapter proxy must remain not for fabrication")
    adapter_proxy = AdapterProxy(radius_m=radius, axial_length_m=length, center_in_ee_m=center)  # type: ignore[arg-type]
    camera_bracket_proxy = _parse_camera_bracket_proxy(raw["camera_bracket_proxy"])

    subset = _mapping(raw["workcell_subset"], "workcell_subset")
    _exact_keys(
        subset,
        {"source_config", "selection_status", "static_primitives", "dynamic_objects"},
        "workcell_subset",
    )
    source_config = _project_path(subset["source_config"], "workcell_subset.source_config")
    if source_config != (PROJECT_ROOT / "configs/workcell/placeholder_geometry.json").resolve():
        raise CompositeConfigError("workcell subset must retain the phase-one source config")
    if subset["selection_status"] != "COPIED_UNCALIBRATED_PLACEHOLDER_SUBSET":
        raise CompositeConfigError("workcell subset must remain explicitly uncalibrated")
    static_raw = subset["static_primitives"]
    dynamic_raw = subset["dynamic_objects"]
    if not isinstance(static_raw, list) or not isinstance(dynamic_raw, list):
        raise CompositeConfigError("workcell primitive collections must be arrays")
    static = tuple(
        _parse_primitive(item, f"workcell_subset.static_primitives[{index}]", dynamic=False)
        for index, item in enumerate(static_raw)
    )
    dynamic = tuple(
        _parse_primitive(item, f"workcell_subset.dynamic_objects[{index}]", dynamic=True)
        for index, item in enumerate(dynamic_raw)
    )
    paths = [item.path for item in (*static, *dynamic)]
    if len(paths) != len(set(paths)):
        raise CompositeConfigError("workcell primitive paths must be unique")
    if set(paths) != REQUIRED_WORKCELL_PATHS:
        raise CompositeConfigError(
            f"workcell subset path set changed; missing={sorted(REQUIRED_WORKCELL_PATHS - set(paths))}, "
            f"extra={sorted(set(paths) - REQUIRED_WORKCELL_PATHS)}"
        )
    names = [item.name for item in dynamic]
    if len(names) != len(set(names)) or set(names) != {"cube", "capsule"}:
        raise CompositeConfigError("dynamic object names must be exactly cube and capsule")
    by_path = {item.path: item for item in (*static, *dynamic)}
    table = by_path["/World/Workcell/Table/Top"]
    if table.shape != "cuboid" or table.size is None:
        raise CompositeConfigError("centered workcell table must remain a cuboid")
    if not _close_vector(table.translation, EXPECTED_TABLE_CENTER):
        raise CompositeConfigError("table must remain centered on the Tianji shoulder midline")
    if not _close_vector(table.size, EXPECTED_TABLE_SIZE):
        raise CompositeConfigError("centered workcell table size changed")
    if not math.isclose(
        table.translation[0], world_to_tianji.translation_m[0], rel_tol=0.0, abs_tol=1.0e-9
    ):
        raise CompositeConfigError("table center and Tianji root must share the lateral x coordinate")

    return CompositePreviewConfig(
        source_path=source_path.resolve(),
        scene_id=_string(raw["scene_id"], "scene_id"),
        identity_status=identity_status,
        assets=assets,
        transforms=transforms,
        adapter_proxy=adapter_proxy,
        camera_bracket_proxy=camera_bracket_proxy,
        static_primitives=static,
        dynamic_objects=dynamic,
        preview_only=True,
        usable_for_training=False,
        usable_for_robot_safety=False,
    )


def load_composite_config(
    path: str | Path | None = None, *, require_assets: bool = True
) -> CompositePreviewConfig:
    """Load the preview contract and optionally require every local input asset."""

    source_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    source_path = source_path.resolve()
    if not source_path.is_file():
        raise CompositeConfigError(f"configuration file does not exist: {source_path}")
    try:
        with source_path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except (json.JSONDecodeError, ValueError) as exc:
        raise CompositeConfigError(f"invalid JSON in {source_path}: {exc}") from exc
    config = parse_composite_config(raw, source_path=source_path)
    _validate_blocked_authority_file(PROJECT_ROOT / "configs/frames/frames.placeholder.json")
    if require_assets:
        missing = [str(asset) for asset in config.assets.required_paths if not asset.is_file()]
        if missing:
            raise CompositeConfigError(f"required local preview assets are missing: {missing}")
        _validate_tianji_source_lock(config)
    return config
