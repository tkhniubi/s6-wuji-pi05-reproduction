"""Restore the operator's observer camera and workspace once, without sensor changes."""
import copy
import json
from pathlib import Path


def scaled_workspace(profile, size, panel_title=None, preview_present=True):
    """Scale captured logical coordinates to this display, preserving docking."""
    result = copy.deepcopy(profile['workspace'])
    sx, sy = [a/b for a, b in zip(size, profile['reference_logical_size'])]

    def transform(node):
        for key, scale in (('width', sx), ('position_x', sx), ('height', sy), ('position_y', sy)):
            if key in node:
                node[key] *= scale
        for child in node.get('children', []):
            transform(child)
        if node.get('title') == '__OPERATOR_PANEL__':
            node['title'] = panel_title
    result = [n for n in result if not (n.get('title') == '__OPERATOR_PANEL__' and not panel_title)
              and not (n.get('title', '').startswith('RealSense |') and not preview_present)]
    for node in result:
        transform(node)
    return result


def restore_observer(profile):
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, Usd, UsdGeom, Sdf
    viewport = get_active_viewport()
    if viewport is None:
        return False
    stage = omni.usd.get_context().get_stage()
    saved = profile['viewport']
    camera = UsdGeom.Camera.Get(stage, saved['camera_path'])
    if not camera:
        camera = UsdGeom.Camera.Define(stage, saved['camera_path'])
    matrix = Gf.Matrix4d(*[v for row in saved['world_matrix'] for v in row])
    # Kit's navigation camera is authored in the session layer. Root-layer
    # transforms can be silently overridden by its stronger session opinions.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        import omni.kit.commands
        omni.kit.commands.create('TransformPrimCommand', path=saved['camera_path'],
            new_transform_matrix=matrix,
            old_transform_matrix=camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
            time_code=Usd.TimeCode.Default(), usd_context_name=viewport.usd_context_name).do()
        camera.GetFocalLengthAttr().Set(saved['focal_length'])
        camera.GetHorizontalApertureAttr().Set(saved['horizontal_aperture'])
        camera.GetVerticalApertureAttr().Set(saved['vertical_aperture'])
        camera.GetClippingRangeAttr().Set(Gf.Vec2f(*saved['clipping_range']))
        camera.GetPrim().CreateAttribute('omni:kit:centerOfInterest', Sdf.ValueTypeNames.Vector3d).Set(
            Gf.Vec3d(*saved.get('center_of_interest', [0., 0., -1.6])))
    viewport.camera_path = saved['camera_path']
    viewport.fill_frame = saved['fill_frame']
    viewport.resolution = tuple(saved['resolution'])
    return True


def schedule_presentation(path, *, panel=None, preview=None, apply_view=True, headless=False, output=None):
    """Kit creates docked windows asynchronously; apply after they exist, only once."""
    profile = json.loads(Path(path).read_text())

    async def apply():
        from .session import atomic_json
        if headless:
            report = dict(schema='operator_presentation_applied.v1', baseline_id=profile['baseline_id'],
                          observer_applied=False, sensor_geometry_changed=False,
                          controls_restored=False, headless=True)
            if output:
                atomic_json(Path(output)/'presentation_applied.json', report)
            return report
        import omni.kit.app
        import omni.ui as ui
        import omni.appwindow
        app = omni.kit.app.get_app()
        if not headless and profile.get('app_size_px'):
            window = omni.appwindow.get_default_app_window()
            window.resize(*profile['app_size_px'])
            window.move(*profile['app_position_px'])
        for _ in range(4):
            await app.next_update_async()
        report = dict(schema='operator_presentation_applied.v1', baseline_id=profile['baseline_id'],
                      observer_applied=False, sensor_geometry_changed=False,
                      controls_restored=False, headless=headless)
        if not headless:
            size = [ui.Workspace.get_main_window_width(), ui.Workspace.get_main_window_height()]
            workspace = scaled_workspace(profile, size, panel.window.title if panel else None, bool(preview))
            ui.Workspace.restore_workspace(workspace, keep_windows_open=True)
            # Await Kit's own restoration so the evidence describes actual windows.
            from omni.ui import workspace_utils
            pending = workspace_utils.restore_workspace_task_global
            if pending:
                await pending
            if preview:
                preview.zoom = profile['preview']['zoom']
                preview._set_streams(profile['preview']['selected_streams'])
                preview.set_fill_mode(profile['preview']['fill_mode'])
            if apply_view:
                report['observer_applied'] = restore_observer(profile)
            for _ in range(3):
                await app.next_update_async()
            report['logical_size'] = size
            if report['observer_applied']:
                from omni.kit.viewport.utility import get_active_viewport
                actual = get_active_viewport().view
                report['view_matrix_max_error'] = max(abs(actual[i][j]-profile['viewport']['view'][i][j])
                                                     for i in range(4) for j in range(4))
                if report['view_matrix_max_error'] > 1e-5:
                    raise RuntimeError('observer camera restore readback differs from capture')
            report['windows'] = [dict(title=w.title, x=w.position_x, y=w.position_y,
                                      width=w.width, height=w.height)
                                 for w in ui.Workspace.get_windows()
                                 if w.title == (panel.window.title if panel else '') or
                                 w.title.startswith('RealSense |') or w.title == 'Viewport']
        if output:
            atomic_json(Path(output)/'presentation_applied.json', report)
        return report
    from omni.kit.async_engine import run_coroutine
    return run_coroutine(apply())
