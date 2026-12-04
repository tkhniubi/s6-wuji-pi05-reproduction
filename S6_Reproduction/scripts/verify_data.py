#!/usr/bin/env python3
"""Stream hashes, validate all episode numerical arrays, inspect each RGB stream."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import av
B=Path(__file__).resolve().parents[1];D=B/'data/lerobot/local/s6_sorting_300_20261101'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
t=time.monotonic();m=json.loads((D/'file_checksums.json').read_text())
for i,x in enumerate(m['files']):
 p=D/x['path'];assert p.is_file() and p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],x['path']
 if i%200==0:print('hashed',i,flush=True)
info=json.loads((D/'meta/info.json').read_text());split=json.loads((B/'model/configs/training_split.json').read_text())
assert len(split['train'])==280 and len(split['val'])==20 and set(split['train']).isdisjoint(split['val'])
assert set(split['train'])|set(split['val'])==set(range(300))
for n,h in split['metadata_sha256'].items():assert sha(D/n)==h,n
frames=0;videos=0
for i in range(300):
 p=D/f'data/chunk-000/episode_{i:06d}.parquet';table=pq.read_table(p);n=len(table);frames+=n
 for k in ('observation.state','action'):
  a=np.asarray(table[k].to_pylist(),dtype=np.float32);assert a.shape==(n,54) and np.isfinite(a).all(),(i,k)
 ts=np.asarray(table['timestamp']);assert np.allclose(ts,np.arange(n)/30,atol=1e-4),i
 assert set(table['episode_index'].to_pylist())=={i}
 for key,feature in info['features'].items():
  if feature['dtype']!='video':continue
  path=D/f'videos/chunk-000/{key}/episode_{i:06d}.mp4'
  with av.open(str(path)) as c:
   st=c.streams.video[0];assert (st.width,st.height)==(848,480)
   assert st.frames==n,(i,key,st.frames,n)
   first=next(c.decode(st));assert first.to_ndarray(format='rgb24').shape==(480,848,3)
  videos+=1
assert frames==570006 and videos==900
result=dict(status='PASS',episodes=300,frames=frames,videos=videos,train=280,val=20,hash_checked_files=len(m['files']),video_check='container frame count and first RGB frame of all 900 streams; not full decode',seconds=time.monotonic()-t)
(B/'validation').mkdir(exist_ok=True);(B/'validation/data.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
