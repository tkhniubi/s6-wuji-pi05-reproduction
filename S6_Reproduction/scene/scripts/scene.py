#!/usr/bin/env python3
"""Portable S6/S8 scene; no Tracker, gloves or ROS control processes."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runtime/source/chopsticks_lab'))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--task',choices=['s6_sorting'],default='s6_sorting')
p.add_argument('--seconds',type=float,default=0,help='0: keep GUI open; headless requires a positive limit')
p.add_argument('--output',type=Path,default=None)
p.add_argument('--policy-url',default=None,help='Optional matching S6 HTTP policy service; default is scene-only')
p.add_argument('--policy-family',choices=['act','pi05'],default='pi05')
p.add_argument('--export-usd',action='store_true')
p.add_argument('--episode-index',type=int,default=5)
p.add_argument('--execution-horizon',type=int,default=8)
AppLauncher.add_app_launcher_args(p)
p.set_defaults(device='cpu',rendering_mode='performance',enable_cameras=True)
a=p.parse_args()
if a.headless and a.seconds<=0:p.error('Headless needs --seconds > 0')
if a.device!='cpu':p.error('Reproduction requires CPU PhysX')
if not 1<=a.execution_horizon<=100:p.error('execution-horizon must be 1..100')
a.output=(a.output or ROOT/'runs'/f'{a.task}_{time.time_ns()}').resolve();a.output.mkdir(parents=True,exist_ok=False)
app=AppLauncher(a).app
import numpy as np
import torch
import isaaclab.sim as sim_utils
from pxr import Usd,UsdUtils
from chopsticks_lab.dual_teleop.scene import create_scene
from chopsticks_lab.dual_teleop.cameras import ThreeCameraRig
from chopsticks_lab.dex_tasks.scene_state import restore_state,state_errors
fixture=ROOT.parent/'evaluation/validation20'/f'episode_{a.episode_index:06d}'
initial=json.loads((fixture/'initial_state.json').read_text())
cfg=json.loads((fixture/'runtime.json').read_text());runtime=cfg['simulation_runtime']
report={'status':'RUNNING','task':a.task,'physics_hz':240,'camera_hz':30,'hardware_commands':0,'weights_included':True,'execution_horizon':a.execution_horizon,'episode_index':a.episode_index,'policy_requests':0}
rig=None
try:
 sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/240,render_interval=8,device='cpu',enable_scene_query_support=True,physx=sim_utils.PhysxCfg(enable_ccd=True),render=sim_utils.RenderCfg(enable_dl_denoiser=True)))
 sim.set_setting('/physics/disableContactProcessing',False)
 sim.set_setting('/app/runLoops/main/rateLimitEnabled',False)
 scene=create_scene(fixture/'cameras.json',task_id=a.task,solver_iterations=tuple(runtime['solver_iterations']),arm_velocity_limit=runtime['arm_drive']['velocity_limit_sim'])
 robot=scene.robot
 rig=ThreeCameraRig(scene,preview=not a.headless,mode='rgb',backend='tiled')
 sim.reset();targets=restore_state(scene,initial)
 sim.physics_sim_view.update_articulations_kinematic();scene.update(0.)
 report['reset_errors']=state_errors(scene,initial)
 assert max(report['reset_errors'].values())<1e-6,report['reset_errors']
 sim.set_camera_view(eye=[1.1,1.5,1.9],target=[-.25,.45,1.0])
 report['joint_count']=len(robot.joint_names);assert report['joint_count']==54
 report['objects']=list(scene.objects);report['scene_metadata']=scene.metadata
 stage=sim_utils.get_current_stage();layers=[]
 for layer in stage.GetUsedLayers():
  if layer.realPath:layers.append(layer.realPath)
 external=[x for x in layers if not Path(x).resolve().is_relative_to(ROOT) and not any(k in x for k in ('isaacsim','IsaacLab','kit/','omni.','pxr'))]
 report['external_scene_layers']=external
 assert not external,external
 if a.export_usd:
  import os
  layer=stage.Flatten()
  def portable_asset(path):
   q=Path(path)
   return os.path.relpath(q,a.output) if q.is_absolute() and q.is_relative_to(ROOT) else path
  UsdUtils.ModifyAssetPaths(layer,portable_asset)
  layer.Export(str(a.output/'scene_structure.usdc'))
  report['usd_note']='Structure/material snapshot; launch script restores recorded articulation state.'
 rig.prepare_render()
 for _ in range(6):sim.render()
 reset_id=0
 def capture(step):
  rig.prepare_render();sim.render();return rig.capture(step=step,sim_time=step/240,reset_id=reset_id)
 sample=capture(0)
 from PIL import Image
 for name,v in sample['frames'].items():
  im=np.asarray(v['rgb']);assert im.shape==(480,848,3) and im.dtype==np.uint8
  assert im.std()>1,'Blank image: '+name
  Image.fromarray(im).save(a.output/(name+'.png'))
 report['rgb_shapes']={name:list(v['rgb'].shape) for name,v in sample['frames'].items()}
 client=executor=None
 if a.policy_url:
  from chopsticks_lab.policy_runtime.client import PolicyClient
  from chopsticks_lab.policy_runtime.execution import EndpointExecutor
  from chopsticks_lab.policy_runtime.contract import from_capture
  client=PolicyClient(a.policy_url,expected_policy_family=a.policy_family)
  expected=json.loads((ROOT.parent/'model/configs/model_bundle.json').read_text())['metadata']['checkpoint_sha256']
  assert client.metadata['checkpoint_sha256']==expected,'Wrong checkpoint for this package'
  settings=cfg['sat1_mapping'];executor=EndpointExecutor(robot.joint_names,cfg['joint_limits_canonical_rad'],initial['targets'],arm_speed=settings.get('max_joint_speed_rad_s',2.),arm_acceleration=settings.get('max_joint_acceleration_rad_s2',10.))
 pending=[]
 state={'run':True,'reset':False};step=0
 if not a.headless:
  import omni.ui as ui
  window=ui.Window('Scene | '+a.task,width=360,height=100)
  with window.frame:
   with ui.VStack():
    ui.Label(a.task+' | 54 DOF | RGB')
    with ui.HStack():
     ui.Button('RUN',clicked_fn=lambda:state.update(run=True));ui.Button('PAU',clicked_fn=lambda:state.update(run=False));ui.Button('RST',clicked_fn=lambda:state.update(reset=True))
 wall=time.monotonic();limit=round(a.seconds*240) if a.seconds else None
 while app.is_running() and (limit is None or step<limit):
  if state['reset']:
   targets=restore_state(scene,initial);scene.update(0.);state['reset']=False
   pending.clear();reset_id+=1
   if client:client.reset(reset_id)
   if executor:executor.reset(initial['targets'])
  if not state['run']:
   app.update();time.sleep(.01);continue
  if client:
   if not pending:
    sample=capture(step);actions,_=client.infer(from_capture(sample,robot.joint_names,reset_id),completed_step=step)
    pending.extend(actions[:a.execution_horizon]);report['policy_requests']+=1
   us,vs=executor.expand(pending.pop(0))
  else:
   us=np.repeat(np.asarray(initial['targets'],np.float32)[None],8,axis=0);vs=np.zeros_like(us)
  for u,v in zip(us,vs):
   robot.set_joint_position_target(torch.as_tensor(u[None],device=robot.device))
   robot.set_joint_velocity_target(torch.as_tensor(v[None],device=robot.device))
   robot.set_joint_effort_target(robot.root_physx_view.get_gravity_compensation_forces())
   scene.write_data_to_sim();sim.step(render=False);scene.update(1/240);step+=1
   assert torch.isfinite(robot.data.joint_pos).all()
   if limit is not None and step>=limit:break
  capture(step)
 from chopsticks_lab.policy_runtime.goal import task_result
 states={name:obj.data.root_state_w[0].detach().cpu().numpy().tolist() for name,obj in scene.objects.items()}
 report['task_result']=task_result([states],scene.metadata['task'])
 report.update(status='PASS',steps=step,sim_seconds=step/240,wall_seconds=time.monotonic()-wall,policy_execution_tested=bool(client),task_success_tested=bool(client))
except Exception as exc:
 report.update(status='FAIL',error=repr(exc));raise
finally:
 (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str)+'\n')
 print('SCENE_REPORT '+str(a.output/'report.json'),flush=True)
 # All report/image/USD writes above are closed before the bounded Kit shutdown.
 import threading,os
 def shutdown_timeout():
  report['shutdown']='KIT_TIMEOUT_EXIT_AFTER_WRITES'
  (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str)+'\n')
  os._exit(0 if report['status']=='PASS' else 1)
 watchdog=threading.Timer(15,shutdown_timeout);watchdog.daemon=True;watchdog.start()
 if rig:
  rig.close()
  camera=rig.tiled_camera
  for annotator in camera._annotators.values():annotator.detach(camera.render_product_paths)
  camera._annotators.clear()
  rig.cameras.clear();rig.tiled_camera=None
  del camera
  rig=None
 import gc
 gc.collect()
 if 'sim' in globals():sim.stop()
 app.close(wait_for_replicator=False)
