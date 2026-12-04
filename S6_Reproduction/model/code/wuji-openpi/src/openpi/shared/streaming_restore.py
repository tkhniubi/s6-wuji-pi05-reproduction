"""Bounded-memory reader for this local Orbax OCDBT/Zarr2 checkpoint.

All source float32 values are rounded to bfloat16 exactly as the official
inference restore requests. Transfers complete before temporary chunks are freed.
No model tensor is quantized below bfloat16 or omitted.
"""
import ctypes
import gc
import itertools
import json
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import tensorstore as ts
from flax import traverse_util


def _trim():
    gc.collect()
    try:ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError,AttributeError):pass


@jax.jit
def _round_reference(x):return x.astype(jnp.bfloat16)


@__import__('functools').partial(jax.jit,donate_argnums=(0,))
def _place(destination,chunk,starts):
    return jax.lax.dynamic_update_slice(destination,chunk,starts)


def restore_params(path,*,sharding=None,report_path=None):
    path=Path(path).resolve();started=time.monotonic()
    metadata=json.loads((path/'_METADATA').read_text())
    if metadata.get('use_zarr3'):raise ValueError('Streaming reader requires recorded Zarr2 format')
    context=ts.Context({'cache_pool':{'total_bytes_limit':0},'data_copy_concurrency':{'limit':1},'file_io_concurrency':{'limit':1}})
    kv={'driver':'ocdbt','base':path.as_uri()+'/'}
    store=ts.KvStore.open(kv,context=context).result()
    leaves={}
    for row in metadata['tree_metadata'].values():
        keys=tuple(x['key'] for x in row['key_metadata'])
        if keys[0]!='params' or keys[-1]!='value' or row['value_metadata']['skip_deserialize']:
            raise ValueError('Unexpected checkpoint leaf '+str(keys))
        leaves[keys]=json.loads(store.read('.'.join(keys)+'/.zarray').result().value)
    keys_on_disk={x.decode()[:-len('/.zarray')] for x in store.list().result() if x.endswith(b'/.zarray')}
    if keys_on_disk!={'.'.join(k) for k in leaves}:raise ValueError('Checkpoint leaf inventory mismatch')
    flat={};audit=[]
    # Largest tensors first: enough contiguous GPU space and early memory check.
    for keys,meta in sorted(leaves.items(),key=lambda x:np.prod(x[1]['shape']),reverse=True):
        source=ts.open({'driver':'zarr','kvstore':kv,'path':'.'.join(keys)+'/'},open=True,context=context).result()
        shape=tuple(meta['shape']);chunks=tuple(meta['chunks']);count=0
        if np.prod(shape)*4<=256*1024*1024:
            raw=source.read().result();host=raw.astype(ml_dtypes.bfloat16);del raw
            value=jax.device_put(host,device=sharding).block_until_ready();del host
            count=1
        else:
            value=jax.device_put(jnp.empty(shape,jnp.bfloat16),device=sharding).block_until_ready()
            for starts in itertools.product(*(range(0,n,c) for n,c in zip(shape,chunks))):
                slices=tuple(slice(s,min(s+c,n)) for s,c,n in zip(starts,chunks,shape))
                raw=source[slices].read().result()
                # Check bitwise rounding on a bounded real source sample.
                sample=raw.ravel()[:128].copy();host=raw.astype(ml_dtypes.bfloat16);del raw
                reference=np.asarray(_round_reference(jax.device_put(sample)))
                if not np.array_equal(reference.view(np.uint16),sample.astype(ml_dtypes.bfloat16).view(np.uint16)):
                    raise ValueError('CPU/GPU bfloat16 rounding differs')
                block=jax.device_put(host,device=sharding).block_until_ready();del host,reference,sample
                value=_place(value,block,starts).block_until_ready();del block
                count+=1;_trim()
        if value.shape!=shape or value.dtype!=jnp.bfloat16:raise ValueError('Restored shape or dtype mismatch')
        flat[keys[1:-1]]=value
        audit.append({'path':'.'.join(keys),'shape':shape,'dtype':'bfloat16','chunks_read':count})
        del source;_trim()
        print('STREAM_RESTORE '+str(len(flat))+'/'+str(len(leaves))+' '+'.'.join(keys),flush=True)
    if report_path:
        Path(report_path).write_text(json.dumps({'status':'PASS_ALL_LEAVES','source':str(path),'seconds':time.monotonic()-started,'leaves':audit},indent=2)+'\n')
    return traverse_util.unflatten_dict(flat)
