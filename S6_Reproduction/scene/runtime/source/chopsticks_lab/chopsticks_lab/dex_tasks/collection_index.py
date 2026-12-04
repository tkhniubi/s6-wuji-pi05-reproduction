"""Small-metadata index during collection. Full byte validation is explicit AUD.

A new operator-OK clip reserves its condition while PENDING_FULL_AUDIT. It is
not a verified demonstration and training/export still uses episode_quality.
No camera directory traversal or control/NPZ readback occurs here.
"""
import hashlib
import json
from pathlib import Path
import time

from .collection import digest
from .collection_records import check_membership
from .clip_library import is_trashed
from .replay import manifest_paths
from ..dual_teleop.session import atomic_json


def metadata_stamp(root):
    names=('trajectory_manifest.json','annotations.jsonl','scene_spec.json',
           'replay_contract.json','control.jsonl','inputs.jsonl','privileged.jsonl',
           'contacts.jsonl','episode_initial_state.json','cameras/frames.jsonl',
           'cameras/writer_summary.json','cameras/rig.json')
    values=[]
    for name in names:
        st=(root/name).stat()
        values.append((name,st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_ino))
    return digest(values)


def reconcile_metadata(campaign, roots, *, only_paths=None):
    path=campaign.root/'metadata_index.json'
    identity=digest(campaign.plan['identity'])
    try: cache=json.loads(path.read_text())
    except (ValueError,OSError): cache={}
    if cache.get('identity')!=identity:
        cache=dict(schema='s6_metadata_index.v1',identity=identity,entries={})
    known={a['path']:(cid,a) for cid,row in campaign.state['cases'].items() for a in row['attempts']}
    paths={Path(p) for p in known} if only_paths is None else {Path(p).resolve() for p in only_paths}
    if only_paths is None: paths.update(p.parent for p in manifest_paths(roots))
    report=dict(schema='s6_metadata_scan.v1',scope='METADATA_ONLY',checked_at=time.time(),
                checked=0,full_camera_checks=0,rejected=[])
    for root in sorted(paths):
        key=str(root.resolve());case_id,previous=known.get(key,(None,None))
        stamp=None
        try:
            m=json.loads((root/'trajectory_manifest.json').read_text())
            meta=m.get('collection',{})
            if case_id is None and meta.get('campaign')!=str(campaign.root):continue
            case_id=case_id or meta.get('case_id')
            if case_id not in campaign.state['cases']:continue
            if is_trashed(root):raise ValueError('clip is in trash')
            check_membership(campaign,root,m)
            stamp=metadata_stamp(root)
            if m.get('status')!='COMPLETE':raise ValueError('recording incomplete')
            if m.get('input_mode')!='live':raise ValueError('synthetic data cannot count as human demonstrations')
            labels=[json.loads(s) for s in (root/'annotations.jsonl').read_text().splitlines() if s.strip()]
            if not labels or labels[-1]['outcome']!='success':raise ValueError('requires operator OK')
            # Small bounded metadata only; never open historical image arrays.
            for name in ('scene_spec.json','replay_contract.json','annotations.jsonl'):
                if hashlib.sha256((root/name).read_bytes()).hexdigest()!=m['sha256'][name]:
                    raise ValueError('metadata checksum mismatch: '+name)
            for name in ('trajectory_writer','camera_writer'):
                writer=m.get(name,{})
                if (not writer.get('finished') or writer.get('error') or writer.get('dropped')
                        or writer.get('dropped_steps') or not writer.get('written')):
                    raise ValueError('writer incomplete: '+name)
            old=cache['entries'].get(key)
            # Existing verification is a historical result, not a current image
            # recheck. Changed metadata invalidates it until an explicit audit.
            if previous and (old is None or old.get('stamp')==stamp):
                eligible,reason=previous['eligible_human'],previous['reason']
            else:
                eligible,reason=False,'PENDING_FULL_AUDIT'
        except (ValueError,KeyError,OSError,TypeError) as exc:
            if case_id not in campaign.state['cases']:continue
            eligible,reason=False,str(exc)
        report['checked']+=1
        cache['entries'][key]=dict(stamp=stamp,reason=reason,verified=eligible)
        campaign.register(case_id,root,eligible,reason)
        if not eligible and reason!='PENDING_FULL_AUDIT':report['rejected'].append(dict(path=key,reason=reason))
    campaign.save()
    report.update(accepted_conditions=campaign.summary()['accepted'],
                  pending_audit=campaign.summary()['pending_audit'])
    atomic_json(path,cache)
    atomic_json(campaign.root/'metadata_scan_report.json',report)
    return report
