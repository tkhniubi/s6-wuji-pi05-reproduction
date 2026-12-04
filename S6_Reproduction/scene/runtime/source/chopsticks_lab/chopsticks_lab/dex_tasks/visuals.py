"""Research-workbench presentation: CAD meshes, bevels, PBR and soft lighting.

No visual is moved independently of its rigid parent. Render-only bevels cut
inside the conservative collision envelope by <=1 mm. No randomization during
acceptance: the same geometry/illumination is reproducible in every capture.
"""
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]


def material(stage,name,color,roughness=.4,metallic=0.,texture=None):
    from pxr import Gf,Sdf,UsdShade
    path='/World/DexLooks/'+name
    mat=UsdShade.Material.Define(stage,path)
    sh=UsdShade.Shader.Define(stage,path+'/Surface');sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic)
    if texture:
        uv=UsdShade.Shader.Define(stage,path+'/UV');uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');uv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        tex=UsdShade.Shader.Define(stage,path+'/Texture');tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(texture))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
        tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat');tex.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        tex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
        sh.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
    sh.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return mat


def rounded_box(size,radius=.001):
    import numpy as np
    import trimesh
    import itertools
    size=np.asarray(size);r=min(radius,float(size.min())*.20)
    sphere=trimesh.creation.icosphere(subdivisions=2,radius=r)
    cores=np.array(list(itertools.product(*[(-d/2+r,d/2-r) for d in size])))
    return trimesh.convex.convex_hull((cores[:,None,:]+sphere.vertices[None,:,:]).reshape(-1,3))


def mesh_prim(stage,path,mesh,mat,offset=(0,0,0),uv_scale=(1,1)):
    import numpy as np
    from pxr import Gf,Sdf,UsdGeom,UsdShade
    vertices=np.asarray(mesh.vertices)+np.asarray(offset)
    geom=UsdGeom.Mesh.Define(stage,path)
    geom.CreatePointsAttr([Gf.Vec3f(*map(float,v)) for v in vertices])
    geom.CreateFaceVertexCountsAttr([3]*len(mesh.faces))
    geom.CreateFaceVertexIndicesAttr(np.asarray(mesh.faces).reshape(-1).tolist())
    geom.CreateSubdivisionSchemeAttr('none')
    geom.CreateNormalsAttr([Gf.Vec3f(*map(float,v)) for v in mesh.vertex_normals]);geom.SetNormalsInterpolation('vertex')
    uv=vertices[:,:2]/np.asarray(uv_scale)
    UsdGeom.PrimvarsAPI(geom).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set([Gf.Vec2f(*map(float,v)) for v in uv])
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    return geom


def _cylinder(stage,path,r,h,position,mat,axis='Z',sections=64):
    import trimesh
    import numpy as np
    m=trimesh.creation.cylinder(radius=r,height=h,sections=sections)
    if axis=='X':m.vertices=np.asarray(m.vertices)[:,[2,0,1]]
    if axis=='Y':m.vertices=np.asarray(m.vertices)[:,[0,2,1]];m.invert()
    return mesh_prim(stage,path,m,mat,position)


def improve_task_visuals(stage,task):
    import numpy as np
    import trimesh
    from pxr import Gf,UsdGeom,UsdShade
    looks={
        'steel':material(stage,'BrushedSteel',(.46,.49,.52),.28,.88),
        'dark':material(stage,'GraphitePolymer',(.025,.032,.038),.46),
        'rubber':material(stage,'GripElastomer',(.022,.025,.028),.8),
        'blue':material(stage,'AnodizedBlue',(.035,.16,.22),.3,.55),
        'red':material(stage,'TerracottaGrip',(.34,.055,.025),.5),
        'white':material(stage,'MedicalPolymer',(.78,.82,.82),.3),
        'amber':material(stage,'AmberBottle',(.22,.09,.025),.23),
        'wood':material(stage,'Birch',(.55,.36,.19),.56,texture=ROOT/'assets/source/dex_task_references/robosuite/robosuite/models/assets/textures/light-wood.png'),
        'ivory':material(stage,'IvoryInlay',(.86,.82,.68),.47)}
    tid=task['task_id'];root='/World/Workcell/DexTask'
    for b in task['bodies']:
        path=root+'/'+b['name'];name=b['name']
        for i,s in enumerate(b['shapes']):
            old=stage.GetPrimAtPath(path+f'/shape_{i:02d}')
            if b.get('render_meshes'):
                UsdGeom.Imageable(old).CreateVisibilityAttr('invisible')
                continue
            kind='blue'
            if name in ('block','insert_block'):kind='wood'
            elif name in ('base','socket','ring'):kind='steel' if i%2==0 else 'dark'
            elif name=='knob':kind='dark' if i==0 else 'ivory'
            elif name=='barrel':kind='white' if i==0 else 'steel'
            elif name=='plunger':kind='white'
            elif name.startswith('tongs'):
                kind='red' if s['color'][0]>.3 and s['color'][1]<.1 else 'rubber' if s['color'][0]<.1 else 'steel'
            elif name=='bottle':kind='amber'
            elif name=='cap':kind='dark' if i==0 else 'ivory'
            elif name=='peg':kind='steel'
            elif name in ('marker','baton'):kind='ivory' if i==0 else 'blue'
            elif name=='marker_cap':kind='dark'
            elif name=='lid':kind='blue' if i==0 else 'steel'
            elif name=='box_base':kind='dark'
            elif name=='cube':kind=('blue','ivory','red')[i%3]
            mat=looks[kind]
            if tid=='s6_sorting':
                mat=material(stage,'Sorting_'+name,s['color'],.42 if name=='basket' else .32)
            if tid=='b6_scissors_card':
                mat=material(stage,'ScissorCard_'+name+('_steel' if name.startswith('scissors') and i<2 else '_grip'),
                             s['color'],.7 if name.startswith('card') else .28,
                             .85 if name.startswith('scissors') and i<2 else 0.)
                if b.get('role') in ('scissors_pickup_stand','card_pickup_stand'):
                    # Distinct metal uprights and soft pads; sharing one
                    # material path would recolour every part as the last pad.
                    metallic=.65 if s['color'][0]>.3 else 0.
                    mat=material(stage,f'PickupStand_{name}_{i}',s['color'],
                                 .3 if metallic else .7,metallic)
            if s['shape']=='mesh':
                UsdShade.MaterialBindingAPI.Apply(old).Bind(mat)
                # Smooth imported CAD while retaining its actual metric mesh.
                data=np.load(s['mesh_file'],allow_pickle=False)
                m=trimesh.Trimesh(data['vertices'],data['faces'],process=False)
                UsdGeom.Mesh(old).CreateNormalsAttr([Gf.Vec3f(*map(float,n)) for n in m.vertex_normals])
                UsdGeom.Mesh(old).SetNormalsInterpolation('vertex')
            else:
                UsdGeom.Imageable(old).CreateVisibilityAttr('invisible')
                if s['shape']=='box':
                    mesh_prim(stage,path+f'/Render_{i:02d}',rounded_box(s['size']),mat,s['position'])
                elif s['shape']=='sphere':
                    mesh_prim(stage,path+f'/Render_{i:02d}',trimesh.creation.icosphere(subdivisions=4,radius=s['radius']),mat,s['position'])
                else:
                    _cylinder(stage,path+f'/Render_{i:02d}',s['radius'],s['height'],s['position'],mat,s['axis'])
        for i,s in enumerate(b.get('render_meshes',[])):
            data=np.load(s['mesh_file'],allow_pickle=False)
            m=trimesh.Trimesh(data['vertices']*s.get('mesh_scale',1.),data['faces'],process=False)
            kind='red' if s['color'][0]>.3 and s['color'][1]<.1 else 'rubber' if s['color'][0]<.1 else 'steel'
            mesh_prim(stage,path+f'/OriginalCAD_{i:02d}',m,looks[kind],s['position'])
        # Details are authored at original metric size and scale with the tool.
        # This is a visual child only; the collision geometry above is scaled
        # explicitly in the recipe, including hollow apertures and joint frames.
        body_path=path;path=body_path+'/Details'
        UsdGeom.Xform.Define(stage,path).AddScaleOp().Set(Gf.Vec3f(task['parameters'].get('scale',1.)))
        if b.get('role')=='cuttable_card' and '_outer_' not in name:
            half_width=b['shapes'][0]['size'][0]/2
            edge=(half_width-.0002)*(1 if '_left_' in name else -1)
            mesh_prim(stage,path+'/CutGuide',rounded_box((.00035,.006,.000025),.000005),
                      looks['dark'],(edge,0,b['shapes'][0]['size'][2]/2+.000015))
        # Practical cues: knurling, hinge barrels, screws, ruler and grip bands.
        # Small decoration is render-only; contact shells remain conservative.
        if name in ('knob','cap'):
            radius=.032 if name=='knob' else .034
            height=.032 if name=='knob' else .030
            for i in range(40):
                theta=i*2*math.pi/40
                _cylinder(stage,path+f'/Knurl_{i}',.00055,height*.82,
                    ((radius-.0002)*math.cos(theta),(radius-.0002)*math.sin(theta),0),looks['dark'],sections=8)
        if name=='base' and tid=='s1_knob':
            for i,(x,y) in enumerate(((-.044,-.032),(.044,-.032),(-.044,.032),(.044,.032))):
                _cylinder(stage,path+f'/Fastener_{i}',.004,.001,(x,y,.0182),looks['dark'])
                mesh_prim(stage,path+f'/FastenerSlot_{i}',rounded_box((.005,.0008,.0003)),looks['steel'],(x,y,.0188))
        if name=='lid':
            single=tid.startswith('s');sx,sy=(.075,.06) if single else (.15,.11)
            for i in range(3):
                _cylinder(stage,path+f'/HingeBarrel_{i}',.0045,sx/6,(-sx/3+i*sx/3,-sy/2,0),looks['steel'],'X')
            # Restrained inset panel, rather than a flat brightly colored block.
            mesh_prim(stage,path+'/InsetPanel',rounded_box((sx*.72,sy*.60,.0006)),looks['dark'],(0,0,.0044))
        if name=='plunger':
            # Scale marks near the exposed shaft. They move with its own body.
            for i in range(8):
                mesh_prim(stage,path+f'/Tick_{i}',rounded_box((.0005,.004 if i%2 else .007,.0003)),
                    looks['dark'],(-.032+i*.008,0,.0066))
        if name in ('marker','baton'):
            size=(.14,.026,.026) if name=='marker' else (.18,.036,.036)
            for i in range(6):
                if name=='marker':
                    _cylinder(stage,path+f'/GripBand_{i}',.0132,.0014,(-size[0]*.30+i*.004,0,0),looks['dark'],'X')
                else:
                    mesh_prim(stage,path+f'/GripBand_{i}',rounded_box((.002,size[1]+.0004,size[2]+.0004),.0008),
                        looks['dark'],(-size[0]*.30+i*.004,0,0))
        if name=='marker_cap':
            for i in range(len(b['shapes'])):
                p=stage.GetPrimAtPath(body_path+f'/shape_{i:02d}')
                UsdGeom.Imageable(p).CreateVisibilityAttr('invisible')
                p=stage.GetPrimAtPath(body_path+f'/Render_{i:02d}')
                if p:UsdGeom.Imageable(p).CreateVisibilityAttr('invisible')
            data=np.load(b['render_mesh']['mesh_file'],allow_pickle=False)
            mesh_prim(stage,path+'/CapShell',trimesh.Trimesh(data['vertices'],data['faces'],process=False),looks['dark'])
            # Visible pen clip follows the cap, with no pose/magnet logic.
            mesh_prim(stage,path+'/PocketClip',rounded_box((.040,.006,.0015)),looks['steel'],(0,0,.0206))
        if name=='basket':
            # Recessed ribs stay on the existing solid side walls. Nothing
            # spans or blocks the opening; no convex hull across the container.
            rib=material(stage,'BasketRibs',(.62,.54,.42),.55)
            for i in range(15):
                x=-.105+i*.015
                for side in (-1,1):
                    mesh_prim(stage,path+f'/Rib_{i}_{side+1}',rounded_box((.002,.001,.063),.0004),
                              rib,(x,side*.0892,0))
            for side in (-1,1):
                mesh_prim(stage,path+f'/RimX_{side+1}',rounded_box((.006,.18,.006),.001),
                          rib,(side*.1165,0,.0395))
                mesh_prim(stage,path+f'/RimY_{side+1}',rounded_box((.226,.006,.006),.001),
                          rib,(0,side*.0865,.0395))
    return dict(profile='LAB_PBR_CAD_V2',geometry='POMDAR_SYRINGE_DEXJOCO_TONGS_SCISSORBOT_BLADES; GRIPS_AND_OTHER_TOOLS_METRIC_PARAMETRIC_CAD',
        bevel_cut_inset_max_m=.001,small_render_details_max_m=.0015,
        contact_and_visual_policy='same rigid parent; imported mesh collisions use convex decomposition; analytic primitives remain conservative')


def improve_workbench(stage,static=None):
    import numpy as np
    from pxr import Gf,UsdGeom,UsdLux,UsdShade
    from ..dual_teleop.scene import dual_workcell_specs
    if static is None:static,_=dual_workcell_specs()
    tabletop=next(s for s in static if s.path.endswith('/Table/Top'))
    top=tabletop.translation[2]+tabletop.size[2]/2
    wood=material(stage,'WorkbenchWood',(.5,.4,.3),.55,texture=ROOT/'assets/source/dex_task_references/robosuite/robosuite/models/assets/textures/light-wood.png')
    dark=material(stage,'WorkbenchFrame',(.04,.05,.055),.35,.7)
    floor=material(stage,'FloorMatte',(.22,.24,.26),.8)
    for spec in static:
        if spec.path.endswith('/Floor'):
            # Keep its collider, but expose the dedicated matte floor render.
            UsdGeom.Imageable(stage.GetPrimAtPath(spec.path)).CreateVisibilityAttr('invisible')
            continue
        if '/Table/' not in spec.path:continue
        prim=stage.GetPrimAtPath(spec.path)
        # Hide only the shape mesh descendants, not the body/root subtree.
        from pxr import Usd
        for p in Usd.PrimRange(prim):
            if p.IsA(UsdGeom.Gprim):UsdGeom.Imageable(p).CreateVisibilityAttr('invisible')
        path='/World/DexPresentation/'+spec.path.split('/')[-1]
        mesh_prim(stage,path,rounded_box(spec.size,.006),wood if spec.path.endswith('/Top') else dark,
            spec.translation,uv_scale=(.55,.55))
    mesh_prim(stage,'/World/DexPresentation/Floor',rounded_box((6.,6.,.01),.001),floor,(-.35,.5,-.006))
    # Soft key/fill/rim using actual area emitters; keep source cameras unchanged.
    dome=UsdLux.DomeLight(stage.GetPrimAtPath('/World/DualLight'))
    if dome:dome.CreateIntensityAttr(350.)
    lights=[('Key',(.6,.2,2.3),1100.,(1.,.94,.84),1.3),
            ('Fill',(-1.2,.5,1.8),650.,(.80,.88,1.),1.2),
            ('Rim',(-.3,1.7,2.1),800.,(1.,1.,1.),.8)]
    for name,eye,intensity,color,size in lights:
        l=UsdLux.RectLight.Define(stage,'/World/DexPresentation/'+name)
        l.CreateWidthAttr(size);l.CreateHeightAttr(size);l.CreateIntensityAttr(intensity)
        l.CreateColorAttr(Gf.Vec3f(*color));l.CreateNormalizeAttr(False)
        matrix=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(-.35,.60,top),Gf.Vec3d(0,0,1)).GetInverse()
        UsdGeom.Xformable(l).AddTransformOp().Set(matrix)
