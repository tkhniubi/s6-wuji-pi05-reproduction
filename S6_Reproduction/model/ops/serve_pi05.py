#!/usr/bin/env python3
"""Official trained S6 policy behind a local, bounded HTTP/NPZ transport."""
import argparse
import dataclasses
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import uuid

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'scene/runtime/source/chopsticks_lab'))
sys.path.insert(0,str(ROOT/'code/wuji-openpi/src'))
import numpy as np
from chopsticks_lab.policy_runtime.contract import check_metadata,observation_digest,pack_npz,unpack_npz,validate_actions,validate_observation

p=argparse.ArgumentParser()
p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/final40000')
p.add_argument('--port',type=int,default=8003)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--warmup',type=Path,required=True)
p.add_argument('--parity-check',action='store_true')
p.add_argument('--num-steps',type=int,default=10)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
os.environ["OPENPI_RESTORE_REPORT"]=str(a.output/"restore.json")
# Fail before allocating model memory if a service is already using this port.
import socket
with socket.socket() as port_probe:
    try:port_probe.bind(('127.0.0.1',a.port))
    except OSError as exc:
        (a.output/'startup_error.json').write_text(json.dumps({'error':'MODEL_PORT_IN_USE','port':a.port,'detail':str(exc)},indent=2)+'\n')
        raise RuntimeError(f'Model port {a.port} is already in use; reuse the running service or stop its terminal first') from exc
logging.basicConfig(level=logging.INFO,force=True)
os.environ.setdefault('OPENPI_DATA_HOME',str(ROOT/'cache/openpi'))
os.environ.setdefault('OPENPI_OFFLINE','1')
import jax
from openpi.policies import policy_config
from openpi.training import config

if jax.default_backend()!='gpu':raise RuntimeError('A validated GPU backend is required')
base=config.get_config('pi05_s6_right27_v1')
bundle=json.loads((ROOT/'configs/model_bundle.json').read_text())
settings=json.loads((ROOT/'configs/training_settings.json').read_text())
data=dataclasses.replace(base.data,repo_id=bundle['metadata']['dataset_id'],
    base_config=dataclasses.replace(base.data.base_config,dataset_root=str(ROOT.parent/settings['dataset_root']),
        episode_split_path=str(ROOT/'configs/training_split.json')))
cfg=dataclasses.replace(base,name='pi05_s6_300_v1',data=data,seed=settings['seed'],
    batch_size=settings['global_batch'],num_train_steps=settings['steps'],fsdp_devices=settings['gpus_per_job'],
    assets_base_dir=str(a.checkpoint/'assets'),
    lr_schedule=dataclasses.replace(base.lr_schedule,warmup_steps=2000,decay_steps=settings['steps']))
norm=a.checkpoint/bundle['metadata']['norm_path']
expected_norm=bundle['metadata']['norm_sha256']
if hashlib.sha256(norm.read_bytes()).hexdigest()!=expected_norm:raise ValueError('Wrong training normalization')
started=time.monotonic()
policy=policy_config.create_trained_policy(cfg,a.checkpoint,sample_kwargs={'num_steps':a.num_steps})
metadata=dict(policy.metadata,server_id=uuid.uuid4().hex,checkpoint=str(a.checkpoint.resolve()),
              norm_sha256=expected_norm,num_steps=a.num_steps,backend='JAX',policy_family='pi05',
              checkpoint_sha256=bundle['metadata']['checkpoint_sha256'],checkpoint_step=40000,
              dataset_id=bundle['metadata']['dataset_id'],config_name=cfg.name,
              transport='s6_http_npz.v1',source_commit='be6b32540546fb4fdd274f5cc86a7f9a67148a4c',
              output_transform='Unnormalize -> AbsoluteActions(right_arm_7) -> right27')
check_metadata(metadata)
metadata['load_seconds']=time.monotonic()-started
with np.load(a.warmup,allow_pickle=False) as data:
    obs={k:data[k].copy() for k in data.files if k.startswith('observation/')}
    obs['prompt']=str(data['prompt'].item())
validate_observation(obs)
started=time.monotonic()
warm=policy.infer(obs,noise=np.random.default_rng(0).standard_normal((100,32)).astype(np.float32))
validate_actions(warm['actions'])
metadata['warmup_seconds']=time.monotonic()-started
metadata['warmup_observation']=str(a.warmup)
metadata['gpu_memory_stats_after_warmup']=jax.devices()[0].memory_stats()
(a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
np.savez_compressed(a.output/'warmup_actions.npz',actions=warm['actions'])
# Fixed direct calls become a transport-parity oracle; they are not closed-loop results.
direct_dir=a.output/'direct'; direct_dir.mkdir()
samples=json.loads((ROOT/'fixtures/validation20/manifest.json').read_text())['samples']
direct_rows=[]
for sample in (samples if a.parity_check else []):
    path=ROOT/'fixtures/validation20'/Path(sample['path']).name
    with np.load(path,allow_pickle=False) as f:
        observation={k:f[k].copy() for k in f.files if k.startswith('observation/')}
        observation['prompt']=str(f['prompt'].item())
    validate_observation(observation)
    seed=int(sample['episode_index'])
    start=time.monotonic()
    actions=validate_actions(policy.infer(observation,noise=np.random.default_rng(seed).standard_normal((100,32)).astype(np.float32))['actions'])
    np.savez_compressed(direct_dir/path.name,actions=actions)
    direct_rows.append(dict(path=str(path),seed=seed,seconds=time.monotonic()-start,shape=list(actions.shape)))
(a.output/'direct.json').write_text(json.dumps(dict(status='PASS',samples=direct_rows),indent=2)+'\n')
lock=threading.Lock()
request_log=(a.output/'requests.jsonl').open('a',buffering=1)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path!='/health':self.send_error(404);return
        body=json.dumps(metadata).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)

    def do_POST(self):
        if self.path!='/infer':self.send_error(404);return
        started=time.monotonic()
        req=None
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=16*1024*1024:raise ValueError('Invalid request size')
            self.connection.settimeout(30.)
            obs,req=unpack_npz(self.rfile.read(size))
            validate_observation(obs)
            if req.get('server_id')!=metadata['server_id'] or req.get('observation_sha256')!=observation_digest(obs):
                raise ValueError('Request server or observation fingerprint mismatch')
            noise=np.random.default_rng(int(req['seed'])).standard_normal((100,32)).astype(np.float32)
            with lock:
                infer_started=time.monotonic()
                result=policy.infer(obs,noise=noise)
                actions=validate_actions(result['actions'])
                infer_seconds=time.monotonic()-infer_started
            reply=dict(request=req,infer_seconds=infer_seconds,total_seconds=time.monotonic()-started)
            blob=pack_npz({'actions':actions},reply)
            self.send_response(200);self.send_header('Content-Type','application/octet-stream');self.send_header('Content-Length',str(len(blob)));self.end_headers();self.wfile.write(blob)
            request_log.write(json.dumps(dict(status='PASS',**reply))+'\n')
        except Exception as exc:
            traceback.print_exc()
            request_log.write(json.dumps(dict(status='FAIL',request=req,error=repr(exc)))+'\n')
            self.send_error(400,str(exc))

    def log_message(self,fmt,*args):
        if self.path!='/health':logging.info(fmt,*args)

print('S6_POLICY_READY '+json.dumps(metadata),flush=True)
server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
try:server.serve_forever()
except KeyboardInterrupt:pass
finally:server.server_close();request_log.close()
