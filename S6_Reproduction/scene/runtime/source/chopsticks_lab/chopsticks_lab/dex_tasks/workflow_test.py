"""Bounded synthetic acceptance of the real GUI/recorder/physics replay path."""
import copy
import json
import math
import time

from .scene_state import capture_state, state_errors
from ..dual_teleop.session import atomic_json


class WorkflowFixture:
    def __init__(self, output, workflow, requests, ui, outcome, scene):
        self.output, self.w, self.requests, self.ui = output, workflow, requests, ui
        self.outcome, self.scene = outcome, scene
        self.stage = 'next_profile'
        self.profiles = list('ABCDE')
        self.layouts, self.checks, self.successes, self.reports = [], {}, [], []
        self.done = False
        self.started = time.monotonic()
        self.clip_kind = 'success'
        self.record_round = 0
        self.paused_once = False
        self.freeze_ticks = 0
        self.timeout = 240.

    def click(self, action):
        if self.ui:
            self.ui.buttons[action].call_clicked_fn()
        else:
            self.requests.request(action)

    def profile(self, value):
        self.w.profile = value
        if self.ui:
            self.ui.profile.model.get_item_value_model().set_value(('AUTO','A','B','C','D','E').index(value))

    def label(self, value):
        self.outcome[0] = value
        if self.ui:
            self.ui.outcome.model.get_item_value_model().set_value((None,'success','failure','discard').index(value))

    def screenshot(self, name):
        if self.ui:
            import omni.kit.renderer_capture
            import omni.appwindow
            omni.kit.renderer_capture.acquire_renderer_capture_interface().capture_next_frame_swapchain(
                str(self.output/(name+'.png')),omni.appwindow.get_default_app_window())

    def tick(self, step, recording, master, targets):
        if time.monotonic()-self.started > self.timeout:
            raise RuntimeError('collection self-test timed out at '+self.stage)
        if self.stage == 'next_profile':
            if self.profiles:
                self.expected = self.profiles.pop(0)
                self.profile(self.expected)
                self.click('NEW'); self.click('NEW')
                self.stage = 'profile_wait'
            else:
                self.profile('AUTO')
                self.click('NEW')
                self.stage = 'auto_wait'
        elif self.stage == 'auto_wait':
            if self.w.mode == 'TEL' and self.w.current_spec.get('profile') == 'A':
                summary = self.w.campaign.summary()
                assert summary['accepted'] == 0 and summary['next_auto']['profile'] == 'A'
                assert summary['remaining'] == self.w.campaign.cfg['quotas']
                self.checks['AUTO_returns_to_first_incomplete_group'] = True
                if self.ui:
                    assert 'A 0/30' in self.ui.progress.text and 'B 0/90' in self.ui.progress.text
                    self.checks['GUI_displays_group_quotas'] = True
                self.screenshot('ui_randomized_case')
                self.case_before = copy.deepcopy(self.w.current_spec)
                self.click('TP'); self.click('RST'); self.click('NEW')
                self.stage = 'reset_wait'
        elif self.stage == 'profile_wait':
            if self.w.mode == 'TEL' and self.w.current_spec.get('profile') == self.expected:
                self.layouts.append(copy.deepcopy(self.w.current_spec))
                self.stage = 'next_profile'
        elif self.stage == 'reset_wait':
            assert not master and self.w.mode == 'TEL'
            assert self.w.current_spec == self.case_before
            assert state_errors(self.scene, self.w.current_start)['objects_m'] < 1e-5
            self.checks['RST_dominates_queued_NEW_and_TP'] = True
            self.checks['all_five_profiles_prepared'] = len(self.layouts) == 5
            self.checks['unique_layouts'] = len({s['signature'] for s in self.layouts}) == 5
            self.stage = 'record_prepare'
        elif self.stage == 'record_prepare':
            # Deliberate pre-REC motion proves restoration uses REC, not NEW state.
            obj = self.scene.objects['red_cube']
            value = obj.data.root_state_w.clone()
            value[:, 0] += .006
            value[:, 2] += .01
            obj.write_root_state_to_sim(value)
            self.click('TP')
            self.stage = 'record_start'
        elif self.stage == 'record_start':
            assert master
            if self.record_round == 0:
                assert (self.ui.outcome_value() if self.ui else self.outcome[0]) == 'success'
                self.checks['REC_defaults_to_OK'] = True
            self.click('REC')
            self.stage = 'record_wait'
        elif self.stage == 'record_wait':
            if not recording:
                return
            self.record_start_step = step-recording.count
            self.clip = recording.root
            if self.record_round == 0:
                assert (self.ui.outcome_value() if self.ui else self.outcome[0]) == 'success'
                assert self.clip.name.startswith('A') and self.clip.name[1:].isdigit()
                self.checks['REC_keeps_OK_and_uses_short_folder'] = True
            if recording.count >= 240:
                if self.ui:
                    assert not self.ui.buttons['NEW'].enabled
                    assert not self.ui.buttons['RPL'].enabled
                    self.checks['GUI_blocks_NEW_RPL_during_REC'] = True
                    self.screenshot('ui_recording')
                self.label(self.clip_kind)
                self.click('REC')
                self.stage = 'record_closed'
        elif self.stage == 'record_closed':
            assert not recording
            self.checks['synthetic_never_counts_as_human'] = self.w.campaign.summary()['accepted'] == 0
            if self.clip_kind == 'failure':
                self.checks['failed_clip_visible_with_FAIL_label'] = any(
                    e['path'] == str(self.clip) and 'FAIL' in e['label'] for e in self.w.entries)
                self.clip_kind = 'discard'
                self.click('REC')
                self.stage = 'drop_wait'
            else:
                snapshot = json.loads((self.clip/'episode_initial_state.json').read_text())
                first = json.loads((self.clip/'control.jsonl').open().readline())
                assert snapshot['step'] == first['step']
                assert snapshot['q'] == first['observation']['q']
                assert abs(snapshot['objects']['red_cube'][0]-self.w.current_start['objects']['red_cube'][0]) > .004
                self.checks['REC_snapshot_is_atomic_and_distinct_from_NEW'] = True
                self.successes.append(str(self.clip))
                self.w.selected = next(i for i,e in enumerate(self.w.entries) if e['path'] == str(self.clip))
                if self.ui:
                    self.ui.refresh_workflow(self.w.status(),False)
                    self.ui.replay_combo.model.get_item_value_model().set_value(self.w.selected)
                    self.ui.speed.model.get_item_value_model().set_value(2 if self.record_round==0 else 3)
                self.w.speed = 2. if self.record_round == 0 else 3.
                self.checks[f'replay_{self.w.speed:g}x_selected'] = True
                self.click('RPL')
                self.stage = 'replay_wait'
        elif self.stage == 'drop_wait':
            if recording and recording.count >= 80:
                self.drop_clip = recording.root
                self.click('RST')
                self.stage = 'drop_closed'
        elif self.stage == 'drop_closed':
            assert not recording and not master
            labels = [json.loads(s) for s in (self.drop_clip/'annotations.jsonl').read_text().splitlines()]
            assert labels[-1]['outcome'] == 'discard'
            self.checks['RST_finishes_recording_as_DROP'] = True
            self.clip_kind = 'success'
            self.stage = 'record_prepare'
        elif self.stage == 'replay_wait':
            assert not master and not recording
            replay = self.w.replay
            if not replay:
                return
            if replay.index >= 60 and not self.paused_once:
                self.click('PAU')
                self.stage = 'pause_wait'
            elif replay.index == len(replay.rows):
                report = replay.report()
                assert report['max_joint_error_rad'] < .01, report
                assert report['max_object_position_error_m'] < .01, report
                self.reports.append(report)
                self.checks['physical_replay_tracks_recorded_state_within_10mrad_10mm'] = True
                self.click('STP')
                self.stage = 'stop_wait'
        elif self.stage == 'pause_wait':
            if not self.freeze_ticks:
                self.frozen_step = step
                self.frozen_state = capture_state(self.scene, targets)
            assert step == self.frozen_step
            assert state_errors(self.scene, self.frozen_state)['objects_m'] < 1e-7
            self.freeze_ticks += 1
            if self.freeze_ticks == 4:
                if self.ui:
                    assert self.ui.buttons['PAU'].text == 'PAU ON'
                    assert not self.ui.buttons['TP'].enabled and not self.ui.buttons['REC'].enabled
                    self.checks['GUI_pause_and_interlocks'] = True
                    self.screenshot('ui_replay_paused')
                self.checks['PAU_freezes_physics'] = True
                self.click('PAU')
                self.paused_once = True
                self.stage = 'replay_wait'
        elif self.stage == 'stop_wait':
            assert self.w.frozen and self.w.replay.stopped
            self.click('RST')
            self.stage = 'return_wait'
        elif self.stage == 'return_wait':
            assert not master and self.w.mode == 'TEL'
            assert state_errors(self.scene, self.w.current_start)['objects_m'] < 1e-5
            self.checks['RST_returns_to_collection_without_counting_replay'] = self.w.campaign.summary()['accepted'] == 0
            if self.record_round == 0:
                self.record_round = 1
                self.profile('B');self.click('NEW')
                self.stage = 'second_case_wait'
            else:
                self.delete_clip = self.clip
                self.w.selected = next(i for i,e in enumerate(self.w.entries) if e['path']==str(self.delete_clip))
                if self.ui:
                    self.ui.replay_combo.model.get_item_value_model().set_value(self.w.selected)
                self.click('DEL')
                self.stage = 'delete_confirm'
        elif self.stage == 'delete_confirm':
            assert self.delete_clip.exists() and self.w.delete_pending
            self.click('DEL')
            self.stage = 'delete_done'
        elif self.stage == 'delete_done':
            assert not self.delete_clip.exists()
            assert all(e['path'] != str(self.delete_clip) for e in self.w.entries)
            self.checks['DEL_confirm_moves_clip_to_trash'] = True
            self.click('UND')
            self.stage = 'undo_done'
        elif self.stage == 'undo_done':
            assert self.delete_clip.exists()
            assert any(e['path']==str(self.delete_clip) for e in self.w.entries)
            self.checks['UND_restores_short_id_and_files'] = True
            self.screenshot('ui_clip_library')
            self.done = True
            self.finish()
        elif self.stage == 'second_case_wait':
            if self.w.mode == 'TEL' and self.w.current_spec['profile'] == 'B':
                self.clip_kind = 'failure'
                self.stage = 'record_prepare'

    def command(self, step, recording, targets, arm_ids, hand_ids, limits):
        if not recording:
            return
        # A smooth nonconstant physical command tests actuation and exact timing.
        # It deliberately does not purport to grasp or sort any object.
        t = recording.count/240
        for side, ids in arm_ids.items():
            joint = ids[1]
            base = self.w.current_start['targets'][joint]
            targets[0, joint] = min(float(limits[joint, 1]),max(float(limits[joint, 0]),
                base+.01*(1-math.cos(math.pi*t))))
        for side, ids in hand_ids.items():
            amplitude = .08 if side == 'right' else .05
            for i, joint in enumerate(ids):
                amount = amplitude*(1-math.cos(math.pi*t))*((i % 4+1)/4)
                targets[0, joint] = min(float(limits[joint, 1]), max(float(limits[joint, 0]), amount))

    def finish(self):
        result = dict(status='PASS' if self.done and all(self.checks.values()) and len(self.reports)==2 else 'FAIL',
            scope='SYNTHETIC_SIMULATION_PIPELINE_NOT_HUMAN_TASK_SUCCESS',
            checks=self.checks, successful_diagnostic_clips=self.successes, replays=self.reports,
            profiles=self.layouts, final_stage=self.stage, elapsed_wall_s=time.monotonic()-self.started,
            real_robot_commands=0, hardware_inputs_opened=0, human_demonstration_count=0)
        atomic_json(self.output/'collection_acceptance.json', result)
        return result


class ResumeFixture(WorkflowFixture):
    """A separate process must load persisted layouts and verified action files."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stage = 'restored'
        self.w.refresh()
        self.saved_case = self.w.current_spec.get('case_id')
        self.count_before = self.w.campaign.summary()['accepted']
        self.entry_indices = [i for i,e in enumerate(self.w.entries) if e['outcome']=='success']

    def tick(self, step, recording, master, targets):
        if time.monotonic()-self.started > self.timeout:
            raise RuntimeError('resume test timed out at '+self.stage)
        assert not master and not recording
        if self.stage == 'restored':
            assert self.saved_case and len(self.entry_indices) == 2
            assert state_errors(self.scene, self.w.current_start)['objects_m'] < 1e-5
            self.checks['new_process_restored_current_case'] = True
            self.stage = 'select'
        elif self.stage == 'select':
            if not self.entry_indices:
                self.done = True
                self.finish()
                return
            self.w.selected = self.entry_indices.pop(0)
            if self.ui:
                self.ui.refresh_workflow(self.w.status(),False)
                self.ui.replay_combo.model.get_item_value_model().set_value(self.w.selected)
            self.click('RPL')
            self.stage = 'replay'
        elif self.stage == 'replay':
            if self.w.replay and self.w.replay.index == len(self.w.replay.rows):
                r = self.w.replay.report()
                if self.w.replay.state_only:
                    expected=self.w.replay.rows[-1]['next_observation']['q']
                    actual=self.scene.robot.data.joint_pos[0].tolist()
                    assert max(abs(a-b) for a,b in zip(expected,actual)) < 1e-6
                    assert not r['physics_reexecution'] and r['physical_task_success']=='NOT_EVALUATED'
                    self.checks['old_version_review_uses_saved_states_without_physics_claim'] = True
                else:
                    assert r['max_joint_error_rad'] < .01, r
                    assert r['max_object_position_error_m'] < .01, r
                self.reports.append(r)
                self.checks['replay_across_process_restart'] = True
                self.click('RST')
                self.stage = 'reset'
        elif self.stage == 'reset':
            assert self.w.mode == 'TEL' and self.w.current_spec['case_id'] == self.saved_case
            assert self.w.campaign.summary()['accepted'] == self.count_before
            self.checks['replay_does_not_change_campaign'] = True
            self.stage = 'select'
