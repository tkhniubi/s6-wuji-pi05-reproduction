"""Bounded loopback HTTP/NPZ client; only stdlib and NumPy in Isaac's process."""
import json
import time
import urllib.error
import urllib.request
import uuid

from .contract import check_metadata,observation_digest,pack_npz,unpack_npz,validate_actions,validate_observation

class PolicyClient:
    def __init__(self,url='http://127.0.0.1:8000',timeout=120.,*,expected_policy_family='pi05'):
        self.url=url.rstrip('/')
        self.timeout=float(timeout)
        self.transport=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with self.transport.open(self.url+'/health',timeout=min(10.,self.timeout)) as response:
            self.metadata=json.load(response)
        check_metadata(self.metadata,expected_policy_family=expected_policy_family)
        self.client_id=uuid.uuid4().hex
        self.sequence=0
        self.reset_id=0

    def reset(self,reset_id):
        self.reset_id=int(reset_id)

    def infer(self,observation,*,completed_step,seed=0):
        validate_observation(observation)
        self.sequence+=1
        request=dict(client_id=self.client_id,sequence=self.sequence,reset_id=self.reset_id,
                     completed_step=int(completed_step),seed=int(seed),observation_sha256=observation_digest(observation),
                     server_id=self.metadata['server_id'])
        body=pack_npz(observation,request)
        started=time.monotonic()
        req=urllib.request.Request(self.url+'/infer',data=body,headers={'Content-Type':'application/octet-stream'})
        try:
            with self.transport.open(req,timeout=self.timeout) as response:
                result,meta=unpack_npz(response.read(4*1024*1024))
        except urllib.error.HTTPError as exc:
            raise RuntimeError('Policy service: '+exc.read(8192).decode(errors='replace')) from exc
        if meta.get('request')!=request or self.reset_id!=request['reset_id']:
            raise ValueError('Stale/mismatched policy response')
        result['actions']=validate_actions(result['actions'])
        meta['roundtrip_seconds']=time.monotonic()-started
        return result['actions'],meta
