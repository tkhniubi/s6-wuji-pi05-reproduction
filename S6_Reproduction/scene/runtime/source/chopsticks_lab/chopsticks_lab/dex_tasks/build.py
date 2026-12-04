"""Author real rigid bodies and passive joints in the live Isaac USD stage."""
import itertools
from .catalog import load_task, local_bounds, validate_recipe


def build_task(stage, task_id):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from ..teleop.sim_assets import _pose
    task=load_task(task_id);validate_recipe(task)
    root="/World/Workcell/DexTask"
    UsdGeom.Xform.Define(stage,root)
    material=UsdShade.Material.Define(stage,root+"/Material")
    mat=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    for key,method in (("friction_static",mat.CreateStaticFrictionAttr),
                       ("friction_dynamic",mat.CreateDynamicFrictionAttr),
                       ("restitution",mat.CreateRestitutionAttr)):
        method(task["parameters"][key])
    objects={}; paths={}; corners={};contact_materials={}
    for body in task["bodies"]:
        name=body["name"];path=root+"/"+name;paths[name]=path
        prim=UsdGeom.Xform.Define(stage,path).GetPrim()
        _pose(prim,body["position"],body["orientation"])
        rigid=UsdPhysics.RigidBodyAPI.Apply(prim)
        rigid.CreateRigidBodyEnabledAttr(True);rigid.CreateKinematicEnabledAttr(body["fixed"])
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(body["mass_kg"])
        p=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        p.CreateSolverPositionIterationCountAttr(body.get('solver_iterations',32));p.CreateSolverVelocityIterationCountAttr(body.get('velocity_iterations',16 if body.get('ccd') else 8))
        p.CreateMaxDepenetrationVelocityAttr(body.get('max_depenetration_velocity_m_s',.5))
        p.CreateLinearDampingAttr(.05);p.CreateAngularDampingAttr(body.get('angular_damping',.05))
        if (task_id=='s6_sorting' or body.get('ccd')) and not body['fixed']:
            p.CreateEnableCCDAttr(True)
        if body.get('speculative_ccd'):
            p.CreateEnableSpeculativeCCDAttr(True)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        for i,s in enumerate(body["shapes"]):
            shape_path=path+f"/shape_{i:02d}"
            if s["shape"]=="mesh":
                import numpy as np
                data=np.load(s['mesh_file'],allow_pickle=False)
                shape=UsdGeom.Mesh.Define(stage,shape_path)
                shape.CreatePointsAttr([Gf.Vec3f(*map(float,v)) for v in data['vertices']*s.get('mesh_scale',1.)])
                shape.CreateFaceVertexCountsAttr([3]*len(data['faces']))
                shape.CreateFaceVertexIndicesAttr(data['faces'].reshape(-1).tolist())
                shape.CreateSubdivisionSchemeAttr('none')
                UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull' if s.get('convex') else 'convexDecomposition')
                if not s.get('convex'):
                    decomposition=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(shape.GetPrim())
                    decomposition.CreateMaxConvexHullsAttr(64 if body.get('ccd') else 32)
                    if body.get('ccd'):decomposition.CreateShrinkWrapAttr(True)
            elif s["shape"]=="box":
                shape=UsdGeom.Cube.Define(stage,shape_path);shape.CreateSizeAttr(1.)
                shape.AddScaleOp().Set(Gf.Vec3f(*s["size"]))
            elif s['shape']=='sphere':
                shape=UsdGeom.Sphere.Define(stage,shape_path);shape.CreateRadiusAttr(s['radius'])
            else:
                shape=UsdGeom.Cylinder.Define(stage,shape_path)
                shape.CreateRadiusAttr(s["radius"]);shape.CreateHeightAttr(s["height"]);shape.CreateAxisAttr(s["axis"])
            # Translation before scale is essential: shape offsets are metric.
            xf=UsdGeom.Xformable(shape)
            scale_ops=xf.GetOrderedXformOps()
            trans=xf.AddTranslateOp();trans.Set(Gf.Vec3d(*s["position"]))
            xf.SetXformOpOrder([trans]+scale_ops)
            shape.CreateDisplayColorAttr([Gf.Vec3f(*s["color"])])
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
            collision=PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim())
            # At 240 Hz a released object can travel ~6 mm in one step.
            # Early contact generation avoids a late first impact with the
            # 7 mm basket floor; rest offset stays zero (no inflated resting gap).
            collision.CreateContactOffsetAttr(body.get('contact_offset_m',.004 if task_id=='s6_sorting' else .001))
            collision.CreateRestOffsetAttr(0.)
            contact_material=material
            if 'friction' in s:
                key=tuple(s['friction'])
                if key not in contact_materials:
                    contact_materials[key]=UsdShade.Material.Define(stage,root+'/ContactMaterial_'+str(len(contact_materials)))
                    api=UsdPhysics.MaterialAPI.Apply(contact_materials[key].GetPrim())
                    api.CreateStaticFrictionAttr(key[0]);api.CreateDynamicFrictionAttr(key[1]);api.CreateRestitutionAttr(0.)
                contact_material=contact_materials[key]
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(contact_material,materialPurpose="physics")
        lo,hi=local_bounds(body)
        corners[name]=[list(v) for v in itertools.product(*zip(lo,hi))]
        objects[name]=RigidObject(RigidObjectCfg(prim_path=path,spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=body["position"],rot=body["orientation"])))
    for body in task['bodies']:
        for other in body.get('filtered_body_pairs',[]):
            UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(paths[body['name']])).CreateFilteredPairsRel().AddTarget(Sdf.Path(paths[other]))
    for j in task["joints"]:
        cls=UsdPhysics.RevoluteJoint if j["kind"]=="revolute" else UsdPhysics.PrismaticJoint
        joint=cls.Define(stage,root+"/joints/"+j["name"])
        joint.CreateBody0Rel().SetTargets([Sdf.Path(paths[j["body0"]])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[j["body1"]])])
        for i,body_name in enumerate((j["body0"],j["body1"])):
            b=next(b for b in task["bodies"] if b["name"]==body_name)
            # The anchor is in world space. Rotated mechanisms need the
            # inverse body rotation, and a shared world joint orientation.
            from scipy.spatial.transform import Rotation
            qb=b['orientation'];qj=j.get('orientation_world_wxyz',[1.,0.,0.,0.])
            rb=Rotation.from_quat(qb[1:]+qb[:1]);rj=Rotation.from_quat(qj[1:]+qj[:1])
            p=rb.inv().apply([a-c for a,c in zip(j['anchor_world'],b['position'])])
            local_q=(rb.inv()*rj).as_quat()
            getattr(joint,f"CreateLocalPos{i}Attr")(Gf.Vec3f(*p))
            getattr(joint,f"CreateLocalRot{i}Attr")(Gf.Quatf(float(local_q[3]),Gf.Vec3f(*map(float,local_q[:3]))))
        joint.CreateAxisAttr(j["axis"])
        # A maximal-coordinate revolute joint clamps finite angles at 180deg.
        # Omitting limits is the PhysX continuous-joint representation.
        if j["kind"]!="revolute" or j["limits"][1]-j["limits"][0]<=360:
            joint.CreateLowerLimitAttr(j["limits"][0]);joint.CreateUpperLimitAttr(j["limits"][1])
        collide=bool(j.get('collision_between_joint_bodies',False))
        joint.CreateCollisionEnabledAttr(collide)
        # Constraint-internal adjacent shapes intentionally overlap; exclude
        # only this named mechanical pair, never tool/hand or tool/table.
        if not collide:
            UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(paths[j["body0"]])).CreateFilteredPairsRel().AddTarget(Sdf.Path(paths[j["body1"]]))
        for a,b in j.get('filtered_shape_pairs',[]):
            pa=paths[j['body0']]+f'/shape_{a:02d}';pb=paths[j['body1']]+f'/shape_{b:02d}'
            UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(pa)).CreateFilteredPairsRel().AddTarget(Sdf.Path(pb))
        drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),"angular" if j["kind"]=="revolute" else "linear")
        drive.CreateTypeAttr("force");drive.CreateStiffnessAttr(j["stiffness"])
        drive.CreateDampingAttr(j["damping"]);drive.CreateTargetPositionAttr(j["rest"])
        drive.CreateMaxForceAttr(j.get('max_force_nm',2. if j["kind"]=="prismatic" else .15))
    task["body_paths"]=paths;task["local_bounds_corners"]=corners
    task["physics"]="PASSIVE_RIGID_BODIES_AND_JOINTS_NO_SCRIPTED_OBJECT_MOTION"
    task['contact_detection']=dict(ccd=task_id=='s6_sorting' or any(b.get('ccd') for b in task['bodies']),
        contact_offset_m=.004 if task_id=='s6_sorting' else .001,rest_offset_m=0.,
        body_overrides={b['name']:b['contact_offset_m'] for b in task['bodies'] if 'contact_offset_m' in b})
    from .visuals import improve_task_visuals
    task['render_profile']=improve_task_visuals(stage,task)
    return objects,task
