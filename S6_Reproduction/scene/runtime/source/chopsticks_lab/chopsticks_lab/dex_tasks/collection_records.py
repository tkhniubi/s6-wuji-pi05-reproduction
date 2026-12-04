"""Reconcile a collection plan against saved clips, without importing Isaac.

Only the same plan, split and saved case specification may contribute.
Unchanged files reuse a persisted quality check; changed/missing files are checked
again. This runs on startup/NEW/REF/REC close, never in the physics-step loop.

Historical collection progress is independent of the currently running code's
replay fingerprint. Each clip's recorded contract remains checksum-verified by
episode_quality; ActionReplay separately requires the matching environment.
"""
import json
from pathlib import Path
import time

from .collection import digest, signature
from .clip_library import is_trashed
from ..dual_teleop.session import atomic_json


def remember_roots(campaign, roots):
    """Remember custom session directories before REC, including crash recovery."""
    path = campaign.root/'recording_roots.json'
    stored = json.loads(path.read_text()).get('roots', []) if path.exists() else []
    paths = {Path(p).resolve() for p in [*stored, *roots]}
    # An ancestor already covers descendants; avoid scanning each session twice.
    paths = sorted(p for p in paths if not any(p != q and p.is_relative_to(q) for q in paths))
    atomic_json(path, dict(schema='s6_recording_roots.v1', roots=[str(p) for p in paths]))
    return paths


def record_stamp(root):
    """Include all file metadata, including camera arrays, to invalidate the cache."""
    entries = []
    for p in sorted(root.rglob('*')):
        if p.is_file():
            st = p.stat()
            entries.append((str(p.relative_to(root)), st.st_size, st.st_mtime_ns,
                            st.st_ctime_ns, st.st_ino, st.st_dev))
    return digest(entries)


def check_membership(campaign, root, manifest):
    meta = manifest.get('collection', {})
    case_id = meta.get('case_id')
    if meta.get('campaign') != str(campaign.root) or case_id not in campaign.state['cases']:
        raise ValueError('recording does not belong to this campaign/case')
    case = next(c for c in campaign.plan['cases'] if c['id'] == case_id)
    expected = json.loads((campaign.root/'cases'/case_id/'scene_spec.json').read_text())
    if (meta != expected or meta.get('profile') != case['profile']
            or meta.get('split') != campaign.plan['identity']['split']
            or meta.get('signature') != signature(meta)
            or manifest.get('task_id') != campaign.task['task_id']):
        raise ValueError('recording group, split or scene specification differs from the plan')
    for name in ('scene_spec.json', 'replay_contract.json'):
        if name not in manifest.get('sha256', {}):
            raise ValueError('recording lacks verified '+name)
    if json.loads((root/'scene_spec.json').read_text()) != expected:
        raise ValueError('recording scene file differs from the plan')
    # Do not compare this historical clip with campaign.contract (the *current*
    # simulator's fingerprint). That fingerprint includes tooling source files:
    # adding an offline exporter previously revoked every saved OK on restart.
    # The saved contract is still verified against its manifest by episode_quality
    # below. Physical replay keeps its stricter runtime compatibility check.


def reconcile_records(campaign, roots, *, only_paths=None):
    from .replay import episode_quality

    cache_path = campaign.root/'quality_cache.json'
    identity = digest(campaign.plan['identity'])
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, ValueError):
        cache = {}
    if cache.get('identity') != identity or cache.get('schema') != 's6_quality_cache.v1':
        cache = dict(schema='s6_quality_cache.v1', identity=identity, entries={})
    known = {a['path']: case_id for case_id, row in campaign.state['cases'].items()
             for a in row['attempts']}
    paths = {Path(p) for p in known} if only_paths is None else {Path(p).resolve() for p in only_paths}
    if only_paths is None:
        for root in roots:
            paths.update(p.parent.resolve() for p in Path(root).glob('**/trajectory_manifest.json')
                         if not is_trashed(p))
    report = dict(schema='s6_collection_scan.v1', checked_at=time.time(), checked=0, reused=0,
                  scope='FULL' if only_paths is None else 'CLIP_UPDATE',
                  accepted_clips=0, rejected=[], unassigned_ok=[], other_campaign_ok=[])
    for root in sorted(paths):
        key = str(root.resolve())
        case_id = known.get(key)
        try:
            manifest = json.loads((root/'trajectory_manifest.json').read_text())
            meta = manifest.get('collection', {})
            belongs = meta.get('campaign') == str(campaign.root)
            if not belongs and case_id is None:
                if manifest.get('task_id') == campaign.task['task_id'] and manifest.get('input_mode') == 'live':
                    labels = [json.loads(s) for s in (root/'annotations.jsonl').read_text().splitlines() if s.strip()]
                    if labels and labels[-1].get('outcome') == 'success':
                        report['other_campaign_ok' if meta.get('campaign') else 'unassigned_ok'].append(key)
                continue
            if case_id is None:
                case_id = meta.get('case_id')
            if case_id not in campaign.state['cases']:
                report['rejected'].append(dict(path=key, reason='unknown case id'))
                continue
            if meta.get('case_id') != case_id:
                raise ValueError('recording case id changed')
            check_membership(campaign, root, manifest)
            stamp = record_stamp(root)
            previous = cache['entries'].get(key)
            if previous and previous['stamp'] == stamp:
                eligible, reason = previous['eligible'], previous['reason']
                report['reused'] += 1
            else:
                report['checked'] += 1
                try:
                    episode_quality(root)
                    eligible, reason = True, 'OPERATOR_OK_AND_DATA_CHECKS'
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    eligible, reason = False, str(exc)
                # A writer changing files during validation cannot produce a cached OK.
                if stamp != record_stamp(root):
                    eligible, reason = False, 'files changed during quality verification'
                cache['entries'][key] = dict(stamp=stamp, eligible=eligible, reason=reason)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if case_id not in campaign.state['cases']:
                continue
            eligible, reason = False, str(exc)
            cache['entries'].pop(key, None)
        campaign.register(case_id, root, eligible, reason)
        if eligible:
            report['accepted_clips'] += 1
        else:
            report['rejected'].append(dict(path=key, case_id=case_id, reason=reason))
    # Count unique conditions, not multiple successful attempts/copies.
    report['accepted_conditions'] = campaign.summary()['accepted']
    atomic_json(cache_path, cache)
    atomic_json(campaign.root/('scan_report.json' if only_paths is None else 'last_clip_check.json'), report)
    campaign.save()
    return report
