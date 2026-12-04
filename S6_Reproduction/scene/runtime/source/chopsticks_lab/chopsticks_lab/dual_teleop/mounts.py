"""Compact provisional flange + locked camera-tilt mount from user video.

Dimensions are design variables, not measured hardware/CAD or a print release.
All components belong to the existing mount body; the visible hinge is locked.
"""
import math


def _mesh(stage, path, points, faces, color, collision=False, smooth=False):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
    import isaaclab.sim as sim_utils
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    mesh.CreateDoubleSidedAttr(True)
    mat = sim_utils.PreviewSurfaceCfg(diffuse_color=color,roughness=.48)
    mat.func(path+"/Material", mat)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material.Get(stage,path+"/Material"))
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        api=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        api.CreateContactOffsetAttr(.001)
        api.CreateRestOffsetAttr(0.)
    return mesh


def _lathe(stage,path,profile,color):
    n=64
    points=[(r*math.cos(2*math.pi*i/n),r*math.sin(2*math.pi*i/n),z) for r,z in profile for i in range(n)]
    faces=[]
    for j in range(len(profile)):
        k=(j+1)%len(profile)
        for i in range(n):
            nxt=(i+1)%n
            faces.append([j*n+i,j*n+nxt,k*n+nxt,k*n+i])
    return _mesh(stage,path,points,faces,color)


def add_compact_mount(stage,parent,camera_path,row,camera_matrix):
    from pxr import Gf, UsdGeom
    import isaaclab.sim as sim_utils
    white=(.80,.82,.83)
    dark=(.055,.065,.075)
    root=parent+"/CameraBracket"
    # Keep the original 18 mm arm-to-hand offset. Filleted stepped flange.
    profile=[(.010,0),(.033,0),(.035,.002),(.035,.010),(.039,.011),
        (.041,.013),(.041,.016),(.039,.018),(.010,.018)]
    _lathe(stage,root+"/SteppedFlange",profile,white)
    envelope=sim_utils.CylinderCfg(radius=.040,height=.016,
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.))
    envelope.func(root+"/FlangeEnvelope",envelope,translation=(0,0,.009))
    UsdGeom.Imageable(stage.GetPrimAtPath(root+"/FlangeEnvelope")).CreateVisibilityAttr("invisible")
    for i in range(6):
        a=2*math.pi*(i+.5)/6
        bolt=sim_utils.CylinderCfg(radius=.0027,height=.0014,visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=dark))
        bolt.func(root+f"/FlangeBolt_{i}",bolt,translation=(.034*math.cos(a),.034*math.sin(a),.0182))
    # Route BELOW the body before turning up behind it. A rear endpoint alone
    # is insufficient: the old straight final segment cut through the lens/body.
    pivot_gl=Gf.Vec3d(.009,-.011,.031)
    sign=row["palm_sign"]
    inverse=camera_matrix.GetInverse()
    centers=[inverse.Transform(Gf.Vec3d(0,sign*.029,.012)),
        inverse.Transform(Gf.Vec3d(0,sign*.042,.013)),
        Gf.Vec3d(.009,-.032,-.015),Gf.Vec3d(.009,-.032,.021),
        Gf.Vec3d(.009,-.030,.027),Gf.Vec3d(.009,-.024,.031),pivot_gl]
    # Two tapered oval cheeks. Segment collision hulls preserve the fork gap.
    for side in (-1,1):
        points=[]
        ring=12
        for j,center in enumerate(centers):
            radius=.0045 if j<2 else .0035
            tangent=(centers[min(j+1,len(centers)-1)]-centers[max(j-1,0)]).GetNormalized()
            normal=Gf.Cross(tangent,Gf.Vec3d(1,0,0)).GetNormalized()
            for i in range(ring):
                a=2*math.pi*i/ring
                point=center+Gf.Vec3d(side*.009+radius*math.cos(a),0,0)+normal*(.004*math.sin(a))
                points.append(tuple(camera_matrix.Transform(point)))
        faces=[]
        for j in range(len(centers)-1):
            for i in range(ring):faces.append([j*ring+i,j*ring+(i+1)%ring,(j+1)*ring+(i+1)%ring,(j+1)*ring+i])
            segment_points=points[j*ring:(j+2)*ring]
            segment_faces=[list(range(ring-1,-1,-1)),list(range(ring,2*ring))]+[
                [i,(i+1)%ring,ring+(i+1)%ring,ring+i] for i in range(ring)]
            m=_mesh(stage,root+f"/ForkCollision_{side+1}_{j}",segment_points,segment_faces,white,collision=True)
            UsdGeom.Imageable(m.GetPrim()).CreateVisibilityAttr("invisible")
        faces += [list(range(ring-1,-1,-1)),list(range(len(points)-ring,len(points)))]
        _mesh(stage,root+f"/RoundedFork_{side+1}",points,faces,white)
    for name,radius,length,color in [("TiltBoss",.0075,.030,white),("TiltScrew",.0033,.032,dark)]:
        cyl=sim_utils.CylinderCfg(radius=radius,height=length,axis="X",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.) if name=="TiltBoss" else None)
        cyl.func(camera_path+"/"+name,cyl,translation=tuple(pivot_gl))
    # Camera-local back plate with two fastener heads, like the user's video.
    plate=sim_utils.CuboidCfg(size=(.034,.028,.004),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=white),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.))
    plate.func(camera_path+"/BackPlate",plate,translation=(.009,0,.0213))
    for side in (-1,1):
        bolt=sim_utils.CylinderCfg(radius=.0023,height=.0018,visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=dark))
        bolt.func(camera_path+f"/PlateScrew_{side+1}",bolt,translation=(.009+side*.01,.006,.0242))
    stage.GetPrimAtPath(root).SetCustomDataByKey("mountStatus","VIDEO_INSPIRED_PROVISIONAL_NOT_MEASURED_OR_MANUFACTURING_CAD")
    return root


def _rounded_xz_block(stage,path,x0,x1,z0,z1,width,radius,color,collision=True,keep_plane=None):
    """Rounded rectangle in the X/Z plane, extruded across local Y."""
    r=min(radius,(x1-x0)/2,(z1-z0)/2)
    outline=[]
    for cx,cz,a0 in ((x1-r,z1-r,0),(x0+r,z1-r,90),(x0+r,z0+r,180),(x1-r,z0+r,270)):
        for i in range(9):
            a=math.radians(a0+i*90/8)
            outline.append((cx+r*math.cos(a),cz+r*math.sin(a)))
    if keep_plane is not None:
        # Clip the head in parent X/Z against the camera's rear clearance plane.
        nx,nz,d=keep_plane
        clipped=[]
        for a,b in zip(outline,outline[1:]+outline[:1]):
            da,db=nx*a[0]+nz*a[1]+d,nx*b[0]+nz*b[1]+d
            if da>=0:clipped.append(a)
            if (da>=0)!=(db>=0):
                t=da/(da-db)
                clipped.append((a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])))
        outline=clipped
    n=len(outline)
    points=[(x,y,z) for y in (-width/2,width/2) for x,z in outline]
    faces=[list(range(n-1,-1,-1)),list(range(n,2*n))]
    faces += [[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
    return _mesh(stage,path,points,faces,color,collision=collision)


def add_global_mast(stage,parent,camera_path,row,camera_matrix):
    """Base-top upright and locked forward tilt, inspired by video(6).

    Link_Stand coordinates: X forward, Y left, Z up. Its top is at local Z=.2 m.
    This is a provisional geometry fit, with no claim of measured dimensions.
    """
    from pxr import Gf, UsdGeom
    import isaaclab.sim as sim_utils
    root=parent+"/HeadCameraBracket"
    # Visibility affects rendering only. Keep this Xform, collider descendants,
    # and the sibling HeadD455 camera on their existing rigid parent.
    bracket = UsdGeom.Xform.Define(stage, root)
    white=(.82,.84,.85);dark=(.035,.045,.055)
    # The camera's nominal body center is 11.5 mm to the left of RGB.
    pivot=camera_matrix.Transform(Gf.Vec3d(-.0115,.015,.034))
    base_z=float(row.get("base_top_in_parent_m",.2))
    plate=sim_utils.CuboidCfg(size=(.125,.125,.008),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=white,roughness=.4))
    plate.func(root+"/BasePlate",plate,translation=(0.,0.,base_z+.004))
    for i,(x,y) in enumerate(((-.048,-.048),(-.048,.048),(.048,-.048),(.048,.048))):
        bolt=sim_utils.CylinderCfg(radius=.003,height=.001,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=dark))
        bolt.func(root+f"/BaseScrew_{i}",bolt,translation=(x,y,base_z+.0085))
    # Narrow lower post, two collars and a clean rounded main upright.
    _rounded_xz_block(stage,root+"/LowerPost",-.022,.014,base_z+.008,base_z+.13,.045,.006,white)
    _rounded_xz_block(stage,root+"/Upright",-.031,.014,base_z+.075,float(pivot[2])+.026,.062,.009,white)
    for i,z in enumerate((base_z+.078,base_z+.125)):
        _rounded_xz_block(stage,root+f"/Collar_{i}",-.034,.017,z,z+.018,.067,.004,white)
        bolt=sim_utils.CylinderCfg(radius=.003,height=.0015,axis="X",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=dark))
        bolt.func(root+f"/CollarScrew_{i}",bolt,translation=(.018,0.,z+.009))
    inverse=camera_matrix.GetInverse()
    _rounded_xz_block(stage,root+"/ForwardHead",-.007,float(pivot[0])+.014,
        float(pivot[2])-.016,float(pivot[2])+.026,.062,.013,white,
        keep_plane=(inverse[0][2],inverse[2][2],inverse[3][2]-.022))
    # Visible adjustment axis, mechanically locked for this simulation.
    for name,r,h,col in (("TiltBoss",.012,.067,white),("TiltBolt",.0035,.070,dark)):
        cyl=sim_utils.CylinderCfg(radius=r,height=h,axis="Y",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=col,roughness=.4))
        cyl.func(root+"/"+name,cyl,translation=tuple(pivot))
    saddle=sim_utils.CuboidCfg(size=(.090,.026,.004),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=white,roughness=.4))
    saddle.func(camera_path+"/BackPlate",saddle,translation=(-.0115,0.,.02335))
    # Show cable routing behind the mast; no flexible-cable dynamics/collision.
    plug=sim_utils.CuboidCfg(size=(.013,.009,.012),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=dark))
    plug.func(camera_path+"/USBPlugVisual",plug,translation=(-.080,0.,.012))
    start=camera_matrix.Transform(Gf.Vec3d(-.086,0.,.012))
    cable=UsdGeom.BasisCurves.Define(stage,root+"/CableVisual")
    cable.CreateTypeAttr("cubic");cable.CreateBasisAttr("bspline");cable.CreateWrapAttr("nonperiodic")
    points=[tuple(start),tuple(start),(-.010,.075,float(pivot[2])-.055),
        (-.040,.060,base_z+.28),(-.041,.044,base_z+.16),
        (-.040,.040,base_z+.02),(-.040,.040,base_z+.02)]
    cable.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    cable.CreateCurveVertexCountsAttr([len(points)]);cable.CreateWidthsAttr([.0055])
    cable.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    cable.CreateDisplayColorAttr([Gf.Vec3f(*dark)])
    # Child spawners call MakeVisible on ancestors; apply after construction.
    bracket.CreateVisibilityAttr('inherited' if row.get('mount_visible', True) else 'invisible')
    stage.GetPrimAtPath(root).SetCustomDataByKey("mountStatus","VIDEO6_CENTRAL_BASE_MOUNT_PROVISIONAL_NOT_CALIBRATED")
    return root
