#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'scene/runtime/source/chopsticks_lab'))
from chopsticks_lab.policy_runtime.client import PolicyClient
p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8003');p.add_argument('--warmup-actions',type=Path,required=True);a=p.parse_args()
with np.load(B/'model/fixtures/validation20/episode_000005_frame_000000.npz',allow_pickle=False) as f:
 obs={k:f[k].copy() for k in f.files if k.startswith('observation/')};obs['prompt']=str(f['prompt'].item())
client=PolicyClient(a.url);actions,meta=client.infer(obs,completed_step=0,seed=0)
with np.load(a.warmup_actions,allow_pickle=False) as f:expected=f['actions']
err=float(np.max(np.abs(actions-expected)));assert err<=1e-6,err
r=dict(status='PASS',shape=list(actions.shape),direct_vs_http_max_abs_rad=err,checkpoint_step=client.metadata['checkpoint_step'],checkpoint_sha256=client.metadata['checkpoint_sha256'],roundtrip_seconds=meta['roundtrip_seconds'])
(B/'validation/policy_transport.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
