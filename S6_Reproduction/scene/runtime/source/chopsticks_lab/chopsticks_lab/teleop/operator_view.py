"""Simulation-only viewing helpers. No robot/input/control dependencies.

The operator view moves only a camera; it NEVER reflects the robot or changes
Tracker coordinates. The local camera is an observer, not the wrist D405.
"""
from __future__ import annotations

VIEW_PRESETS = {
    "inspection": ((2.2, 2.5, 2.0), (-0.35, 0.3, 1.0)),
    "operator": ((-0.35, -1.65, 2.75), (-0.20, 0.35, 1.02)),
}
LOCAL_EYE = (0.82, -0.12, 1.43)
LOCAL_TARGET = (0.20, 0.40, 1.02)
LOCAL_CAMERA_PATH = "/World/TeleopViews/PickupObserver"
# Offline FK candidate only: r_mount ~(.20,.20,1.16), fingers forward/down30deg.
# Runtime still checks imported joint limits and holds; not a real robot pose.
PICKUP_HOVER_JOINTS_RAD = (-.7938180245, .644734723, .3044841238, -1.7244758948,
                         -1.3980284531, -.0598689433, -.4612223823)
# User-selected forward open-hand/vertical-palm ready pose, not elbow-locked.
# Offline official-chain FK, simulation-only; robot +Y forward, +Z up.
# r_mount +X (thumb) up, +Y (palmar) left, -Z (fingers) forward.
HUMAN_READY_JOINTS_RAD = (-.18008726194, -1.23127370313, .08781645591, -.56497910816,
                        -.08492275556, .22344594405, -.13191067937)
HUMAN_READY_TCP_POSITION_M = (-.1244, .615, 1.122988386)
HUMAN_READY_TCP_QUATERNION_WXYZ = (.5, .5, -.5, .5)
HUMAN_READY_LOCAL_EYE = (-1.05, .05, 1.50)
HUMAN_READY_LOCAL_TARGET = (-.23, .70, 1.08)


def initial_arm_joint_positions(name):
    presets = {"inspection": (0.,)*7, "bent-test": (0., .4, 0., -.8, 0., .3, 0.),
               "pickup-hover": PICKUP_HOVER_JOINTS_RAD, "human-ready": HUMAN_READY_JOINTS_RAD}
    try:
        return presets[name]
    except (KeyError, TypeError) as exc:
        raise ValueError("unknown initial arm pose") from exc


def view_pose(name):
    try:
        return VIEW_PRESETS[name]
    except (KeyError, TypeError) as exc:
        raise ValueError("view must be operator or inspection") from exc


class LocalTaskView:
    """Independent, movable 640x400 observer viewport; no control callbacks."""

    def __init__(self, *, eye=LOCAL_EYE, target=LOCAL_TARGET):
        from pxr import Gf, Sdf, UsdGeom
        import omni.usd
        import omni.ui as ui
        from omni.kit.viewport.utility import create_viewport_window
        stage = omni.usd.get_context().get_stage()
        camera = UsdGeom.Camera.Define(stage, LOCAL_CAMERA_PATH)
        camera.CreateFocalLengthAttr(30.0)
        camera.CreateHorizontalApertureAttr(24.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 10.0))
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        UsdGeom.Xformable(camera).MakeMatrixXform().Set(matrix.GetInverse())
        camera.GetPrim().SetCustomDataByKey("purpose", "OBSERVER_ONLY_NOT_D405_OR_CALIBRATION")
        self.window = create_viewport_window("Pickup Close-up (observer)", width=640, height=400,
            position_x=780, position_y=480, camera_path=Sdf.Path(LOCAL_CAMERA_PATH),
            flags=ui.WINDOW_FLAGS_NO_FOCUS_ON_APPEARING | ui.WINDOW_FLAGS_NO_SAVED_SETTINGS,
            usd_drop_support=False)
        if self.window is None:
            raise RuntimeError("local observer viewport creation failed")
        self.window.viewport_api.fill_frame = False
        self.window.viewport_api.resolution = (640, 400)

    def close(self):
        self.window.destroy()


class ControlPointMarker:
    """Small cyan sphere at r_mount's actual link origin, without collisions."""

    def __init__(self):
        from pxr import Gf, UsdGeom
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        root = UsdGeom.Xform.Define(stage, "/World/TeleopViews/ControlPoint_r_mount")
        self.translation = root.AddTranslateOp()
        self.orientation = root.AddOrientOp()
        sphere = UsdGeom.Sphere.Define(stage, root.GetPath().AppendChild("Origin"))
        sphere.CreateRadiusAttr(0.009)
        sphere.CreateDisplayColorAttr([Gf.Vec3f(0.0, 0.9, 1.0)])
        for name, axis, color in (("X",(.065,0,0),(1,0,0)),("Y",(0,.065,0),(0,1,0)),("Z",(0,0,.065),(0,.3,1))):
            curve = UsdGeom.BasisCurves.Define(stage, root.GetPath().AppendChild(name))
            curve.CreateTypeAttr("linear")
            curve.CreateCurveVertexCountsAttr([2])
            curve.CreatePointsAttr([Gf.Vec3f(0),Gf.Vec3f(*axis)])
            curve.CreateWidthsAttr([.003])
            curve.SetWidthsInterpolation("constant")
            curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        root.GetPrim().SetCustomDataByKey("purpose", "ACTUAL_R_MOUNT_ORIGIN_NOT_JOINT_AXIS_OR_CHOPSTICK_TIP")

    def update(self, position, quaternion_wxyz):
        from pxr import Gf
        self.translation.Set(Gf.Vec3d(*position))
        self.orientation.Set(Gf.Quatf(quaternion_wxyz[0],Gf.Vec3f(*quaternion_wxyz[1:])))
