"""Compare physical replay contracts, with explicit hashed bookkeeping exceptions."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
ORIGINAL=Path('/home/dm/Project/chopsticks')

def relocated(path):
    path=Path(path)
    if path.is_relative_to(ORIGINAL):
        return ROOT/path.relative_to(ORIGINAL)
    return path

def logical_paths(value):
    if isinstance(value,str):return value.replace(str(ROOT),str(ORIGINAL))
    if isinstance(value,list):return [logical_paths(v) for v in value]
    if isinstance(value,dict):return {logical_paths(k):logical_paths(v) for k,v in value.items()}
    return value

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def verify_recorded_sources(contract):
    exceptions=json.loads((ROOT/'configs/inference/s6_bookkeeping_exceptions.json').read_text())
    rows=[]
    for category in ('layers','construction_inputs','builders'):
        for old in contract[category]:
            path=Path(old['path'])
            actual=file_sha(relocated(path))
            status='IDENTICAL'
            if actual!=old['sha256']:
                allowance=exceptions.get(str(path),{})
                if (category!='builders' or actual!=allowance.get('current_sha256')
                        or old['sha256'] not in allowance.get('recorded_sha256',[])):
                    raise ValueError('Unreviewed source/asset change: '+str(path))
                status='REVIEWED_COLLECTION_BOOKKEEPING_ONLY'
            rows.append(dict(path=str(path),category=category,recorded_sha256=old['sha256'],current_sha256=actual,status=status))
    return rows

def compare_runtime_contract(recorded,actual,source_checks):
    old=copy.deepcopy(recorded);new=logical_paths(copy.deepcopy(actual))
    old.pop('fingerprint',None);new.pop('fingerprint',None)
    exceptions={r['path'] for r in source_checks if r['status']=='REVIEWED_COLLECTION_BOOKKEEPING_ONLY'}
    for data in (old,new):
        for row in data['builders']:
            if row['path'] in exceptions:
                row.pop('bytes',None);row['sha256']='REVIEWED_COLLECTION_BOOKKEEPING_ONLY'
    allowed_new=json.loads((ROOT/'configs/inference/s6_bookkeeping_exceptions.json').read_text()).get('allowed_current_only',{})
    recorded_paths={r['path'] for r in old['builders']}
    added=[]
    for row in new['builders']:
        if row['path'] not in recorded_paths:
            expected=allowed_new.get(row['path'],{}).get('sha256')
            if expected is None or row['sha256']!=expected or file_sha(relocated(row['path']))!=expected:
                raise ValueError('Unreviewed additional runtime builder: '+row['path'])
            added.append(row['path'])
    new['builders']=[r for r in new['builders'] if r['path'] not in added]
    differences=[k for k in set(old)|set(new) if old.get(k)!=new.get(k)]
    if differences:raise ValueError('Runtime physical contract differs: '+str(differences))
    return dict(status='PASS_PHYSICAL_AND_CAMERA_CONTRACT',bookkeeping_exceptions=sorted(exceptions),reviewed_offline_additions=added,
                recorded_fingerprint=recorded['fingerprint'],runtime_fingerprint=actual['fingerprint'])
