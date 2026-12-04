"""Render-only card guides and truthful feedback for released seam bonds.

These surface patches follow the existing rigid cells. They never move a cell,
change collision, or draw a fictitious gap: a dark cut rim and a light cut face
identify a released bond even while the two physical edges remain touching.
"""

ROOT = '/World/Workcell/DexTask'
GUIDES = ('CutGuide', 'CutGuideBack')
CUT_SURFACES = ('CutRim', 'CutRimBack', 'CutFace')


def _surface(stage, path, points, material, visible):
    from pxr import Gf, UsdGeom, UsdShade
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateVisibilityAttr('inherited' if visible else 'invisible')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def add_card_cut_visuals(stage, body):
    """Author front/back guides and initially hidden cut surfaces on one cell.

    The old ``Details/CutGuide`` path is retained. Only inner card cells have a
    cutting edge; outer cells and non-card bodies are ignored.
    """
    if body.get('role') != 'cuttable_card' or '_outer_' in body['name']:
        return
    from .visuals import material
    name = body['name']
    sign = 1. if '_left_' in name else -1.
    width, length, thickness = body['shapes'][0]['size']
    hx, hy, hz = width/2, length/2, thickness/2
    path = ROOT + '/' + name + '/Details'
    guide = material(stage, 'CardUncutGuide', (.045, .055, .065), .85)
    rim = material(stage, 'CardReleasedRim', (.12, .095, .055), .9)
    face = material(stage, 'CardReleasedFace', (.99, .95, .80), .95)
    # Ten micrometres avoid coplanar flicker; XY stays inside the real cell.
    skin = .00001

    def flat(x0, x1, half_length, z):
        return [(sign*x0, -half_length, z), (sign*x1, -half_length, z),
                (sign*x1, half_length, z), (sign*x0, half_length, z)]

    for suffix, side in (('', 1.), ('Back', -1.)):
        _surface(stage, path + '/CutGuide' + suffix,
                 flat(hx-.0008, hx-.0002, min(.003, hy*.8), side*(hz+skin)),
                 guide, True)
        _surface(stage, path + '/CutRim' + suffix,
                 flat(hx-.0004, hx, hy*.98, side*(hz+skin)), rim, False)
    # This is the actual X edge, not a ribbon stretching between the halves.
    _surface(stage, path + '/CutFace',
             [(sign*hx, -hy*.98, -hz), (sign*hx, hy*.98, -hz),
              (sign*hx, hy*.98, hz), (sign*hx, -hy*.98, hz)], face, False)


def update_cut_visual(stage, cfg, i, released):
    """Reflect one real seam state; ``False`` restores its uncut appearance.

    ``cfg`` is ``task['cutting']``. Missing visuals are intentionally harmless
    for physics-only benches and recordings made before these visual cues.
    Returns the number of existing surface prims visited.
    """
    from pxr import UsdGeom
    seam = cfg['seams'][i]
    visited = 0
    for side in ('left', 'right'):
        path = ROOT + '/' + seam[side] + '/Details/'
        for name in GUIDES + CUT_SURFACES:
            prim = stage.GetPrimAtPath(path + name)
            if not prim:
                continue
            visible = not released if name in GUIDES else bool(released)
            value = 'inherited' if visible else 'invisible'
            attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
            if attr.Get() != value:
                attr.Set(value)
            visited += 1
    return visited
