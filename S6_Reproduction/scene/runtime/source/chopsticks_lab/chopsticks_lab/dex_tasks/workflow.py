"""Single-window collection/replay state. All scene writes occur between physics steps."""
import copy
from datetime import datetime
import json
from pathlib import Path
import time

from .collection import Campaign
from .scene_state import capture_state, restore_state, restore_lights, state_errors
from .replay import ActionReplay, SavedStateReview, discover
from .collection_records import reconcile_records, remember_roots
from .clip_library import ClipLibrary, ReplayPacer
from ..dual_teleop.session import atomic_json


class CollectionWorkflow:
    def __init__(self, scene, targets, contract, campaign_root, cfg, replay_roots, output,
                 *, split='train', test_only=False, library_path=None):
        self.scene = scene
        self.baseline = capture_state(scene, targets)
        self.current_start = copy.deepcopy(self.baseline)
        self.current_spec = {'profile': 'BASELINE'}
        self.contract, self.cfg = contract, cfg
        self.campaign = Campaign(campaign_root, scene.metadata['task'], cfg, contract['fingerprint'], split) if cfg else None
        self.replay_roots, self.output = list(replay_roots), Path(output)
        if self.campaign:
            self.replay_roots = remember_roots(self.campaign, self.replay_roots)
        self.library = ClipLibrary(library_path or self.output/'clip_library.json',
                                   scene.metadata['task']['task_id'], self.replay_roots)
        self.delete_pending = None
        self.undo_available = False
        self.pacer = ReplayPacer()
        self.test_only = test_only
        self.mode = 'TEL'
        self.profile = 'AUTO'
        self.pending_spec = None
        self.settle_remaining = 0
        self.entries = []
        self.selected = 0
        self.replay = None
        self.replay_report_dir = None
        self.speed = 1.
        self.message = ''
        self.last_report = None
        self.scan_report = None
        self.refresh()
        if self.campaign and self.campaign.state['current']:
            folder = self.campaign.root/'cases'/self.campaign.state['current']
            self.current_spec = json.loads((folder/'scene_spec.json').read_text())
            self.current_start = self.with_current_home(json.loads((folder/'settled_start.json').read_text()))
            restore_state(scene, self.current_start)

    def with_current_home(self, state):
        """Reuse the sampled objects/lights, but obey this launch's arm/hand home.

        Saved demonstrations and their replay-start snapshots are never rewritten.
        """
        state = copy.deepcopy(state)
        if state['joints_native'] != self.baseline['joints_native']:
            raise ValueError('cached case has different robot joints')
        for name in ('q', 'dq', 'targets', 'robot_root'):
            state[name] = copy.deepcopy(self.baseline[name])
        return state

    @property
    def busy(self):
        return self.mode != 'TEL'

    @property
    def frozen(self):
        return self.mode == 'RPL' and not self.replay.running

    def refresh(self, *, reconcile=True):
        self.delete_pending = None
        if reconcile:
            self.recover_attempts()
        old = self.entries[self.selected]['path'] if self.entries and self.selected < len(self.entries) else None
        self.entries = self.library.annotate(discover(self.replay_roots, self.scene.metadata['task']['task_id'],
                                                     allow_diagnostic=self.test_only))
        self.selected = next((i for i, e in enumerate(self.entries) if e['path'] == old), 0)
        self.undo_available = self.library.can_undo()

    def new(self):
        if self.busy or not self.campaign:
            raise ValueError('NEW unavailable in this mode/task')
        self.recover_attempts()
        spec = self.campaign.choose(self.profile)
        snapshot = self.campaign.root/'cases'/spec['case_id']/'settled_start.json'
        if snapshot.exists():
            self.current_spec = spec
            self.current_start = self.with_current_home(json.loads(snapshot.read_text()))
            result = restore_state(self.scene, self.current_start)
            self.campaign.ready(spec, self.current_start)
            self.message = 'NEW '+spec['case_id']+' '+spec['profile']+' RDY'
            return result
        value = copy.deepcopy(self.baseline)
        for name, pose in spec['objects'].items():
            value['objects'][name] = pose+[0.]*6
        value['dq'] = [0.]*len(value['q'])
        for name, scale in spec['light_scales'].items():
            value['lights'][name]['inputs:intensity'] *= scale
        result = restore_state(self.scene, value)
        self.pending_spec = spec
        self.settle_remaining = self.cfg['settle_steps']
        self.mode = 'PREP'
        self.message = 'NEW '+spec['case_id']+' PREP'
        return result

    def after_prepare(self, targets):
        self.settle_remaining -= 1
        if self.settle_remaining:
            return
        actual = capture_state(self.scene, targets)
        spec = self.pending_spec
        for name, pose in spec['objects'].items():
            state = actual['objects'][name]
            if (max(abs(state[i]-pose[i]) for i in (0, 1)) > .01
                    or abs(state[2]-pose[2]) > .015
                    or max(abs(x) for x in state[7:]) > .05):
                self.mode = 'TEL'
                self.pending_spec = None
                restore_state(self.scene, self.current_start)
                self.campaign.event('PREP_FAILED', case_id=spec['case_id'], object=name)
                raise ValueError('layout did not settle: '+name+'; previous case restored')
        self.current_start, self.current_spec = actual, spec
        self.campaign.ready(spec, actual)
        self.mode, self.pending_spec = 'TEL', None
        self.message = 'NEW '+spec['case_id']+' '+spec['profile']+' RDY'

    def reset(self):
        self.delete_pending = None
        self.pacer.reset()
        if self.replay:
            self.save_report()
        self.replay = None
        self.mode = 'TEL'
        self.pending_spec = None
        self.message = 'RST | ALL OFF'
        return restore_state(self.scene, self.current_start)

    def start_replay(self):
        if self.busy and self.mode != 'RPL':
            raise ValueError('scene still preparing')
        if not self.entries:
            raise ValueError('no saved clips found')
        entry = self.entries[self.selected]
        try:
            replay = ActionReplay(entry['path'], self.contract, allow_diagnostic=self.test_only,
                                  include_unsuccessful=True)
        except ValueError as exc:
            if 'replay environment/configuration differs' not in str(exc):
                raise
            replay = SavedStateReview(entry['path'],self.contract,allow_diagnostic=self.test_only)
        if self.replay:
            self.save_report()
        result = restore_state(self.scene, replay.initial)
        self.replay = replay
        self.mode = 'RPL'
        self.delete_pending = None
        self.pacer.reset()
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.replay_report_dir = self.output/'replays'/replay.root.name/stamp
        self.replay_report_dir.mkdir(parents=True)
        atomic_json(self.replay_report_dir/'restore_check.json', state_errors(self.scene, replay.initial))
        self.message = 'RPL VIEW' if replay.state_only else 'RPL ACT'
        return result

    def reserve_clip(self):
        return self.library.reserve(self.output/'recordings')

    def delete_selected(self):
        if self.busy or not self.entries:
            raise ValueError('stop replay and select a saved clip first')
        entry = self.entries[self.selected]
        now = time.monotonic()
        if (not self.delete_pending or self.delete_pending['path'] != entry['path']
                or now > self.delete_pending['until']):
            self.delete_pending = dict(path=entry['path'], until=now+5.)
            self.message = 'DEL? '+entry['label']+' | DEL again'
            return None
        result = self.library.delete(entry['path'])
        self.refresh()
        self.message = 'DEL '+result['clip_id']+' | UND to restore'
        return result

    def undo_delete(self):
        if self.busy:
            raise ValueError('stop replay before restoring a clip')
        result = self.library.undo()
        self.refresh()
        self.selected = next(i for i,e in enumerate(self.entries) if e['path']==result['original'])
        self.message = 'UND '+result['clip_id']
        return result

    def save_report(self):
        if self.replay and self.replay_report_dir:
            self.last_report = self.replay.report()
            atomic_json(self.replay_report_dir/'replay_report.json', self.last_report)

    def after_replay(self, mount_ids):
        self.replay.after(self.scene, mount_ids)
        if self.replay.index == len(self.replay.rows):
            self.message = 'RPL END | RST -> TEL'
            self.save_report()

    def finished_clip(self, root):
        # The saved manifest identifies the case, even after recovery or a stale UI.
        if not any(Path(root).resolve().is_relative_to(Path(p).resolve()) for p in self.replay_roots):
            self.replay_roots.append(Path(root).resolve())
            if self.campaign:
                self.replay_roots = remember_roots(self.campaign, self.replay_roots)
        if self.campaign:
            reconcile_records(self.campaign, [], only_paths=[root])
        self.refresh(reconcile=False)

    def recover_attempts(self):
        """Recount existing OKs, including changed labels and missing/corrupt clips."""
        if self.campaign:
            self.scan_report = reconcile_records(self.campaign, self.replay_roots)

    def status(self):
        return dict(mode=self.mode, profile=self.profile, case_id=self.current_spec.get('case_id'),
                    campaign=self.campaign.summary() if self.campaign else None,
                    scan_report=self.scan_report,
                    replay_entries=self.entries, selected=self.selected, message=self.message,
                    delete_pending=bool(self.delete_pending and time.monotonic()<self.delete_pending['until']),
                    can_undo=self.undo_available,
                    replay=self.replay.report() if self.replay else None,
                    paused=self.replay.paused if self.replay else False,
                    replay_running=self.replay.running if self.replay else False, speed=self.speed)

    def close(self):
        self.save_report()
        if self.campaign:
            self.campaign.close()
