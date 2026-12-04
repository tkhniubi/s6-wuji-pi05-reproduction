"""Persistent, locked collection plans and bounded s6 layout sampling; no Isaac imports."""
import copy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

from ..dual_teleop.session import atomic_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def footprint(body):
    # s6 primitives are upright; the basket uses a conservative enclosing circle.
    if body['name'] == 'basket':
        return math.hypot(.12, .09)
    shape = body['shapes'][0]
    return math.hypot(*[x / 2 for x in shape['size'][:2]]) if shape['shape'] == 'box' else shape['radius']


def validate_spec(spec, task, cfg):
    from .catalog import world_bounds
    bodies = {b['name']: b for b in task['bodies']}
    if set(spec['objects']) != set(bodies):
        raise ValueError('scene must preserve every object and the movable basket')
    bounds = cfg['table_xy_bounds_m']
    entries = list(spec['objects'].items())
    extents = {}
    for name, pose in entries:
        if len(pose) != 7 or not all(math.isfinite(v) for v in pose):
            raise ValueError('invalid object pose')
        if abs(sum(v*v for v in pose[3:])-1) > 1e-5:
            raise ValueError('invalid orientation')
        # Use the actual oriented footprint's conservative world AABB. A circle
        # around the basket rejects the operator's clear, rectangular layout.
        body = dict(bodies[name], position=pose[:3], orientation=pose[3:])
        lo, hi = extents[name] = world_bounds(body)
        if any(lo[i] < bounds[i][0] or hi[i] > bounds[i][1] for i in (0, 1)):
            raise ValueError('object outside collection table envelope: '+name)
    for i, (name, p) in enumerate(entries):
        for other, q in entries[i+1:]:
            lo, hi = extents[name]
            qlo, qhi = extents[other]
            gap = math.hypot(*(max(0., lo[k]-qhi[k], qlo[k]-hi[k]) for k in (0, 1)))
            required = (cfg.get('basket_surface_gap_m', cfg['minimum_surface_gap_m'])
                        if 'basket' in (name, other) else cfg['minimum_surface_gap_m'])
            if gap < required:
                raise ValueError('insufficient approach clearance: '+name+'/'+other)
    return True


def signature(spec):
    return digest({'objects': {k: [round(v, 5) for v in p] for k, p in spec['objects'].items()},
                   'light_scales': spec['light_scales']})


def near_duplicate(a, b, cfg):
    if set(a['objects']) != set(b['objects']):
        return False
    names = sorted(a['objects'])
    rms = math.sqrt(sum((a['objects'][n][i]-b['objects'][n][i])**2
                        for n in names for i in (0, 1))/(2*len(names)))
    if rms >= cfg['near_duplicate_position_rms_m']:
        return False
    for name in names:
        if 'cube' not in name and name != 'basket':
            continue
        yaw = lambda p: math.degrees(2*math.atan2(p[6], p[3]))
        period = 90 if 'cube' in name else 180
        delta = abs((yaw(a['objects'][name])-yaw(b['objects'][name])+period/2) % period-period/2)
        if delta >= cfg['near_duplicate_yaw_deg']:
            return False
    # Tiny light differences alone do not count as a distinct layout.
    return True


def sample_spec(task, cfg, profile, seed):
    if task['task_id'] != 's6_sorting' or profile not in 'ABCDE':
        raise ValueError('randomization is implemented for s6 and profiles A-E only')
    rng = random.Random(seed)
    poses = {b['name']: list(b['position'])+list(b['orientation']) for b in task['bodies']}
    names = [n for n in poses if n != 'basket']
    slots = {n: poses[n][:2] for n in names}
    if profile != 'A':
        target_slots = rng.sample(cfg['target_slots'], 2)
        assignment = dict(zip(('red_cube', 'blue_sphere'), target_slots))
        remaining = [n for n in names if n not in target_slots]
        rng.shuffle(remaining)
        assignment.update(zip([n for n in names if n not in assignment], remaining))
        for name, slot in assignment.items():
            poses[name][:2] = slots[slot][:]
    jitter = cfg['small_jitter_m'] if profile == 'A' else cfg['layout_jitter_m']
    for name in names:
        for i in (0, 1):
            poses[name][i] += rng.uniform(-jitter, jitter)
        if profile != 'A' and 'cube' in name:
            angle = math.radians(rng.uniform(*cfg['cube_yaw_deg']))/2
            poses[name][3:] = [math.cos(angle), 0., 0., math.sin(angle)]
    if profile in ('C', 'E'):
        for i, amount in enumerate(cfg['basket_xy_jitter_m']):
            poses['basket'][i] += rng.uniform(-amount, amount)
        angle = math.radians(rng.uniform(*cfg['basket_yaw_deg']))/2
        poses['basket'][3:] = [math.cos(angle), 0., 0., math.sin(angle)]
    scales = {n: rng.uniform(*cfg['light_intensity_scale']) if profile in ('D', 'E') else 1.
              for n in ('/World/DualLight', '/World/DexPresentation/Key',
                        '/World/DexPresentation/Fill', '/World/DexPresentation/Rim')}
    spec = dict(schema='s6_scene_spec.v1', profile=profile, seed=seed,
                sampler_version=cfg['sampler_version'], objects=poses, light_scales=scales)
    validate_spec(spec, task, cfg)
    spec['signature'] = signature(spec)
    return spec


class Campaign:
    def __init__(self, root, task, cfg, contract, split='train'):
        if split not in ('train', 'validation'):
            raise ValueError('unknown collection split')
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root/'campaign.lock').open('a+')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock.close()
            raise ValueError('campaign already open in another simulator')
        self.task, self.cfg = copy.deepcopy(task), copy.deepcopy(cfg)
        self.contract = contract
        try:
            path = self.root/'plan.json'
            identity = dict(task_id=task['task_id'], config=cfg, task_signature=digest(task),
                            contract=contract, split=split)
            if path.exists():
                self.plan = json.loads(path.read_text())
            else:
                if (cfg.get('schema') != 's6_collection.v1'
                        or set(cfg.get('quotas', {})) != set('ABCDE')
                        or any(type(n) is not int or n < 0 for n in cfg['quotas'].values())):
                    raise ValueError('invalid collection configuration')
                seed_offset = 0 if split == 'train' else 1000000007
                groups = ['A']*cfg['quotas']['A']
                rest = [g for g in 'BCDE' for _ in range(cfg['quotas'][g])]
                random.Random(cfg['seed']+seed_offset).shuffle(rest)
                groups += rest
                self.plan = dict(schema='s6_campaign.v1', identity=identity,
                    cases=[dict(id=f'{i+1:04d}', profile=g, seed=cfg['seed']+seed_offset+i*100003)
                           for i, g in enumerate(groups)])
                atomic_json(path, self.plan)
            # Configuration changes are recorded, not a startup admission gate.
            # Keep the original plan/seeds and saved cases intact when resuming.
            differences = sorted(k for k in self.plan['identity'].keys() | identity.keys()
                                 if self.plan['identity'].get(k) != identity.get(k))
            atomic_json(self.root/'runtime_configuration.json', dict(
                schema='s6_campaign_runtime.v1', checked_at=time.time(),
                policy='CONTINUE_WITH_EXISTING_PLAN', changed_fields=differences,
                plan_identity=self.plan['identity'], runtime_identity=identity))
            if differences:
                self.event('CONFIG_CHANGED_CONTINUE', changed_fields=differences,
                           plan_identity=self.plan['identity'], runtime_identity=identity)
            self.state = json.loads((self.root/'progress.json').read_text()) if (self.root/'progress.json').exists() else {
                'schema': 's6_progress.v1', 'current': None, 'cases': {}, 'human_success_cases': 0}
            # attempts are the source of truth after a crash between append and progress replace.
            for case in self.plan['cases']:
                row = self.state['cases'].setdefault(case['id'], {'attempts': [], 'accepted': None})
                attempts = self.root/'cases'/case['id']/'attempts.jsonl'
                if attempts.exists():
                    # Later audit events supersede earlier eligibility for the same clip.
                    latest = {}
                    for line in attempts.read_text().splitlines():
                        if line:
                            attempt = json.loads(line)
                            latest[attempt['path']] = attempt
                    row['attempts'] = list(latest.values())
                    row['accepted'] = next((a['path'] for a in row['attempts'] if a['eligible_human']), None)
            self.save()
        except Exception:
            self.close()
            raise

    def save(self):
        for row in self.state['cases'].values():
            row['accepted'] = next((a['path'] for a in row['attempts'] if a['eligible_human']), None)
        self.state['human_success_cases'] = sum(bool(c['accepted']) for c in self.state['cases'].values())
        atomic_json(self.root/'progress.json', self.state)
        cases = []
        for case in self.plan['cases']:
            row = self.state['cases'][case['id']]
            path = self.root/'cases'/case['id']/'scene_spec.json'
            spec = json.loads(path.read_text()) if path.exists() else None
            cases.append(dict(case_id=case['id'], profile=case['profile'], planned_seed=case['seed'],
                status='OK' if row['accepted'] else 'PENDING' if spec else 'UNPREPARED',
                accepted_episode=row['accepted'], attempt_count=len(row['attempts']),
                seed=spec['seed'] if spec else None, signature=spec['signature'] if spec else None,
                objects=spec['objects'] if spec else None, light_scales=spec['light_scales'] if spec else None))
        atomic_json(self.root/'coverage.json', dict(schema='s6_coverage.v1',
            **self.summary(), cases=cases, selection_policy='A_TO_E_FIRST_INCOMPLETE_GROUP'))

    def event(self, action, **fields):
        with (self.root/'events.jsonl').open('a') as f:
            f.write(json.dumps(dict(action=action, wall_time=time.time(), **fields), allow_nan=False)+'\n')

    def pending(self, profile='AUTO'):
        if profile not in ('AUTO', 'A', 'B', 'C', 'D', 'E'):
            raise ValueError('unknown collection profile: '+str(profile))
        candidates = [c for c in self.plan['cases'] if not self.state['cases'][c['id']]['accepted']
                      and (profile == 'AUTO' or c['profile'] == profile)]
        if profile == 'AUTO' and candidates:
            group = min(c['profile'] for c in candidates)
            candidates = [c for c in candidates if c['profile'] == group]
        # Within the earliest incomplete group, visit unseen cases before retries.
        candidates.sort(key=lambda c: (self.state['cases'][c['id']].get('presented_at', 0), c['id']))
        return candidates

    def choose(self, profile='AUTO'):
        candidates = self.pending(profile)
        if not candidates:
            raise ValueError('quota complete for '+profile)
        case = candidates[0]
        folder = self.root/'cases'/case['id']
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/'scene_spec.json'
        if path.exists():
            spec = json.loads(path.read_text())
        else:
            existing = [json.loads(p.read_text()) for p in (self.root/'cases').glob('*/scene_spec.json')]
            for attempt in range(self.cfg['max_candidate_attempts']):
                try:
                    spec = sample_spec(self.task, self.cfg, case['profile'], case['seed']+attempt)
                except ValueError:
                    continue
                if any(signature(spec) == signature(s) or near_duplicate(spec, s, self.cfg) for s in existing):
                    continue
                spec.update(case_id=case['id'], split=self.plan['identity']['split'],
                            campaign=str(self.root), candidate_attempt=attempt)
                atomic_json(path, spec)
                break
            else:
                raise ValueError('candidate budget exhausted; previous scene retained')
        self.state['cases'][case['id']]['presented_at'] = time.time()
        self.save()
        return spec

    def ready(self, spec, snapshot):
        folder = self.root/'cases'/spec['case_id']
        path = folder/'settled_start.json'
        if not path.exists():
            atomic_json(path, snapshot)
        self.state['current'] = spec['case_id']
        self.state['cases'][spec['case_id']]['ready'] = True
        self.save()
        self.event('READY', case_id=spec['case_id'])

    def register(self, case_id, episode, eligible, reason):
        row = self.state['cases'][case_id]
        path = str(Path(episode).resolve())
        previous = next((a for a in row['attempts'] if a['path'] == path), None)
        if previous and previous['eligible_human'] == bool(eligible) and previous['reason'] == reason:
            return
        attempt = dict(path=path, eligible_human=bool(eligible), reason=reason, wall_time=time.time())
        folder = self.root/'cases'/case_id
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/'attempts.jsonl').open('a') as f:
            f.write(json.dumps(attempt)+'\n')
        # Preserve first-seen order, just like journal recovery in __init__.
        # Rechecking eligibility must not silently replace a case's original
        # successful clip with a later retry of the same condition.
        if previous:
            row['attempts'] = [attempt if a['path'] == path else a for a in row['attempts']]
        else:
            row['attempts'].append(attempt)
        self.save()

    def summary(self):
        groups = {g: sum(bool(self.state['cases'][c['id']]['accepted']) for c in self.plan['cases']
                         if c['profile'] == g) for g in 'ABCDE'}
        quotas = {g: sum(c['profile'] == g for c in self.plan['cases']) for g in 'ABCDE'}
        pending = self.pending()
        return dict(root=str(self.root), current=self.state['current'],
                    accepted=self.state['human_success_cases'], total=len(self.plan['cases']),
                    groups=groups, quotas=quotas,
                    remaining={g: quotas[g]-groups[g] for g in 'ABCDE'},
                    next_auto=dict(case_id=pending[0]['id'], profile=pending[0]['profile']) if pending else None)

    def close(self):
        if not self.lock.closed:
            fcntl.flock(self.lock, fcntl.LOCK_UN)
            self.lock.close()
