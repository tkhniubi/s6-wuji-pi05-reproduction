"""Simulation operator console. Input callbacks enqueue; physics loop executes.

No ROS or robot device API. The optional child reads HUMAN gloves only.
"""
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess

CHANNELS = {'LA': ('left', 'arm'), 'RA': ('right', 'arm'),
            'LH': ('left', 'hand'), 'RH': ('right', 'hand')}
KEYS = {f'NUMPAD_{i}': name for i, name in enumerate(CHANNELS, 1)}
POLICY = 'LOCAL_GUI_TOGGLES_1_2_ARMS_3_4_HANDS'


def format_hand_quality(readiness, glove_input=None, reconnect=None):
    """Persistent hand status, independent of the last clicked arm button."""
    rows = []
    for short, side in (('LH', 'left'), ('RH', 'right')):
        info = readiness.get('hands', {}).get(side, {})
        reason = info.get('reason', 'G_MISS_OR_STALE')
        child = (glove_input or {}).get('sides', {}).get(side, {})
        retry = (reconnect or {}).get(side, {})
        if reason not in ('TP_OFF', 'G_PROFILE_BLOCKED'):
            if retry.get('pending'):
                reason = 'G_CONNECTING'
            elif child.get('state') == 'EXIT':
                reason = child.get('error_code') or 'G_EXIT'
            elif (retry.get('reason') not in (None, 'FOLLOWING', 'G_CONNECTING')
                  and not info.get('ready', False)):
                reason = retry['reason']
        confidence = info.get('confidence_min')
        if confidence is None:
            rows.append(f'{short}: {reason}')
            continue
        mode = 'LOG' if info.get('policy') == 'record' else 'CHK'
        warning = ' LOW' if info.get('quality_warning') else ''
        rows.append(f"{short}: {reason} C={confidence:.3f}/{info['threshold']:.2f} {mode}{warning}")
    return '\n'.join(rows)


class PanelRequests:
    """RST dominates every action already queued in the same physics interval."""
    def __init__(self):
        self.queue = deque()
        self.reset_pending = False
        self.down = set()
        self.editing = False

    def request(self, action):
        if action not in (*CHANNELS, 'TP', 'REC', 'RST', 'NEW', 'RPL', 'PAU', 'STP', 'REF', 'DEL', 'UND'):
            raise ValueError('unknown panel action')
        if action in ('NEW', 'RPL', 'REF', 'DEL', 'UND') and action in self.queue:
            return  # a double click in one physics interval is one operation
        if action == 'RST':
            self.queue.clear()
            self.reset_pending = True
        if not self.reset_pending or action == 'RST':
            self.queue.append(action)

    def key(self, name, event):
        if name not in KEYS: return False
        if event == 'KEY_RELEASE':
            self.down.discard(name)
        elif event == 'KEY_PRESS' and name not in self.down:
            self.down.add(name)
            if not self.editing: self.request(KEYS[name])
        return True  # KEY_REPEAT never toggles; release is required after Reset.

    def drain(self):
        actions = ['RST'] if self.reset_pending else list(self.queue)
        self.queue.clear()
        self.reset_pending = False
        return actions


class OwnedGloveInput:
    """Start on explicit TP click, retain across resets, close only own child."""
    def __init__(self, repo, output, port, *, test_only=False, python_path=None, sides='both'):
        self.repo, self.output, self.port = Path(repo), Path(output), port
        self.test_only = test_only
        if sides not in ('left','right','both'): raise ValueError('invalid glove sides')
        self.sides = sides
        self.process = self.log = None
        self.log_path = None
        self._exit_report_key = None
        self._exit_report = {}
        self.python_path=Path(python_path) if python_path else Path.home()/'.local/share/chopsticks/venvs/wuji-input/bin/python'

    def start(self):
        if self.test_only: return
        if self.process and self.process.poll() is None: return
        if self.log: self.log.close()
        python = self.python_path
        if not python.is_file(): raise RuntimeError('glove Python missing: '+str(python))
        root = self.output/'inputs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        root.mkdir(parents=True, exist_ok=False)
        self.log_path = root/'gloves.log'
        self.log = self.log_path.open('w')
        # Kit's private extension/ABI paths must not leak into the SDK venv.
        env = os.environ.copy()
        for k in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','LD_PRELOAD',
                  'CARB_APP_PATH','EXP_PATH','ISAAC_PATH'):
            env.pop(k,None)
        env['PYTHONUNBUFFERED']='1'
        try:
            self.process = subprocess.Popen([str(python),str(self.repo/'scripts/teleop/dual_glove_bridge.py'),
                '--live','--sides',self.sides,'--udp-port',str(self.port),'--report',str(root/'report.json')],
                cwd=self.repo, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception:
            self.log.close(); self.log = None
            raise

    def status(self):
        if self.test_only: return {'state':'SYNTHETIC', 'device_connections':0}
        code = self.process.poll() if self.process else None
        state = 'OFF' if self.process is None else 'RUN' if code is None else 'EXIT'
        error = None
        if state == 'EXIT' and self.log_path:
            key = (str(self.log_path), code)
            if key != self._exit_report_key:
                self._exit_report_key = key
                try:
                    self._exit_report = json.loads(self.log_path.with_name('report.json').read_text())
                    if not isinstance(self._exit_report, dict): self._exit_report = {}
                except (OSError, ValueError):
                    self._exit_report = {}
            error = self._exit_report.get('error')
        error_code = (None if state != 'EXIT' else
                      'G_NOT_FOUND' if error == 'Device not found' else
                      'G_DISCONNECTED' if error == 'Device disconnected' else 'G_EXIT')
        return {'state': state,
                'pid': self.process.pid if self.process else None,
                'exit_code': code, 'error': error, 'error_code': error_code,
                'log': str(self.log_path) if self.log_path else None}

    def close(self):
        if self.process and self.process.poll() is None:
            for sig, timeout in ((signal.SIGINT,5),(signal.SIGTERM,3),(signal.SIGKILL,3)):
                if self.process.poll() is not None: break
                try: os.killpg(self.process.pid,sig)
                except ProcessLookupError: break
                try: self.process.wait(timeout=timeout)
                except subprocess.TimeoutExpired: continue
        if self.log: self.log.close(); self.log = None


class OwnedGloveInputGroup:
    """Separate human-input processes: a missing glove cannot block its peer."""
    def __init__(self, repo, output, port, *, sides, test_only=False, python_path=None):
        if any(s not in ('left','right') for s in sides) or len(set(sides)) != len(sides):
            raise ValueError('invalid glove side selection')
        self.children = {s: OwnedGloveInput(repo,output,port,test_only=test_only,
                         python_path=python_path,sides=s) for s in sides}
        self.errors = {}

    def start(self):
        for side in self.children: self.start_side(side)
        # TP/Tracker stay available when an input glove process cannot start.

    def start_side(self, side):
        """Retry only the selected exited child; a running peer is untouched."""
        if side not in self.children:
            raise ValueError('glove side not selected: '+side)
        self.errors.pop(side, None)
        try:
            self.children[side].start()
        except (OSError, RuntimeError) as exc:
            self.errors[side] = str(exc)
            return False
        return True

    def status(self):
        children = {s:c.status() for s,c in self.children.items()}
        states = [v['state'] for v in children.values()]
        state = ('OFF' if not states or all(v=='OFF' for v in states) else
                 'SYNTHETIC' if all(v=='SYNTHETIC' for v in states) else
                 'RUN' if all(v=='RUN' for v in states) else
                 'PART' if any(v=='RUN' for v in states) else 'EXIT')
        return dict(state=state,sides=children,errors=getattr(self,'errors',{}),
                    exit_code=next((v.get('exit_code') for v in children.values()
                                    if v.get('exit_code') is not None),None))

    def close(self):
        for child in self.children.values(): child.close()


class HandInputRetry:
    """A bounded, cancellable LH/RH click while its input is reconnecting.

    A dropout never creates a request. Only a new operator click does; RST,
    TP OFF, another click, process failure or timeout cancels that request.
    The adapter still validates identity, sequence, age and configured quality.
    """
    def __init__(self, timeout_s=8.):
        self.timeout_s = timeout_s
        self.pending = {}
        self.reasons = {}

    def cancel(self, side=None):
        for s in (('left', 'right') if side is None else (side,)):
            self.pending.pop(s, None)
            self.reasons.pop(s, None)

    def snapshot(self):
        return {s: dict(pending=s in self.pending, reason=self.reasons.get(s),
                        **self.pending.get(s, {})) for s in ('left', 'right')}

    def toggle(self, coordinator, inputs, side, now):
        if side not in ('left', 'right'): raise ValueError('invalid hand side')
        name = 'LH' if side == 'left' else 'RH'
        if side in self.pending or coordinator.hand_enabled[side]:
            self.cancel(side)
            coordinator.set_hand_enabled(side, False, now)
            return name+' OFF'
        status = coordinator.hand_readiness(side, now)
        self.reasons.pop(side, None)
        if status['ready']:
            coordinator.set_hand_enabled(side, True, now)
            return name+' ON'
        if status['reason'] != 'G_MISS_OR_STALE':
            return name+' OFF | '+status['reason']
        # start_side is nonblocking and does not restart a running process.
        if not inputs.start_side(side):
            self.reasons[side] = 'G_START_FAILED'
            return name+' OFF | G_START_FAILED'
        self.pending[side] = dict(requested_at=now, deadline=now+self.timeout_s)
        self.reasons[side] = 'G_CONNECTING'
        return name+' WAIT | G_CONNECTING'

    def poll(self, coordinator, inputs, now):
        events = []
        children = inputs.status().get('sides', {}) if self.pending else {}
        for side, item in list(self.pending.items()):
            status = coordinator.hand_readiness(side, now)
            child = children.get(side, {})
            reason = None
            if status['reason'] in ('TP_OFF', 'G_PROFILE_BLOCKED'):
                reason = status['reason']
            elif now >= item['deadline']:
                reason = 'G_WAIT_TIMEOUT'
            elif child.get('state') == 'EXIT':
                reason = child.get('error_code') or 'G_EXIT'
            elif status['reason'] == 'G_LOW_QUALITY':
                reason = 'G_LOW_QUALITY'
            elif status['ready']:
                sample = coordinator.hands.samples[side]
                if sample.source_time >= item['requested_at']:
                    if coordinator.set_hand_enabled(side, True, now):
                        reason = 'FOLLOWING'
            if reason is None: continue
            self.pending.pop(side, None)
            self.reasons[side] = reason
            if reason != 'FOLLOWING': coordinator.set_hand_enabled(side, False, now)
            name = 'LH' if side == 'left' else 'RH'
            events.append(dict(side=side, reason=reason, time=now,
                message=name+(' ON' if reason == 'FOLLOWING' else ' OFF | '+reason)))
        return events


def task_font_kit_args(task):
    """Register only the title's extra glyphs before Kit builds its font atlas."""
    if not task:
        return []
    import hashlib
    for font in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                 '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'):
        if Path(font).is_file():
            break
    else:
        return []
    glyphs = ''.join(sorted(set(task['title'])))
    cache = Path.home()/'.cache/chopsticks/task_title_glyphs'
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/(hashlib.sha256(glyphs.encode('utf-8')).hexdigest()+'.txt')
    if not path.exists():
        path.write_text(glyphs, encoding='utf-8')
    return [f'--/app/font/customFontPath={font}',
            f'--/app/font/customRegionFiles=[{path}]']


def add_task_heading(task):
    """Show loaded task identity separately from changing control/status text."""
    if not task:
        return None
    import omni.ui as ui
    with ui.VStack(height=66, spacing=2):
        ui.Label(task['task_id'], height=20, identifier='dual_task_id',
                 style={'font_size': 16})
        # Use the startup font atlas: a per-widget font override drops CJK glyphs.
        title = ui.Label(task['title'], height=44, word_wrap=True,
                         identifier='dual_task_title', style={'font_size': 16})
    return title


class OperatorPanel:
    """Abbreviations only on buttons. Meaning lives in the Chinese manual."""
    def __init__(self, requests, source_ip='', workflow=False, task=None):
        import omni.ui as ui
        import omni.appwindow
        import carb.input
        self.requests = requests
        self.buttons = {}
        self.workflow_enabled = workflow
        self.entry_paths = None
        self.replay_combo = None
        window_title = 'Dual Tracker + Wuji | SIM'+(' | '+task['task_id'] if task else '')
        self.window = ui.Window(window_title, width=500,
            height=(570 if workflow and task else 540 if workflow else 460)+(71 if task else 0),
            position_x=20, position_y=140 if workflow else 260)
        with self.window.frame:
            with ui.VStack(spacing=5):
                self.task_label = add_task_heading(task)
                with ui.HStack(height=25):
                    ui.Label('IP',width=30)
                    self.ip = ui.StringField()
                    self.ip.model.set_value(source_ip)
                    self.ip.model.add_begin_edit_fn(lambda _:setattr(requests,'editing',True))
                    self.ip.model.add_end_edit_fn(lambda _:setattr(requests,'editing',False))
                for names in (('RST','TP'),('LA','RA'),('LH','RH')):
                    with ui.HStack(height=40,spacing=6):
                        for name in names:
                            self.buttons[name] = ui.Button(name,clicked_fn=lambda n=name:requests.request(n))
                with ui.HStack(height=38,spacing=6):
                    self.buttons['REC'] = ui.Button('REC OFF',clicked_fn=lambda:requests.request('REC'))
                    self.outcome = ui.ComboBox(1,'UNL','OK','FAIL','DROP',width=100)
                if workflow:
                    with ui.HStack(height=28,spacing=6):
                        self.profile = ui.ComboBox(0,'AUTO','A','B','C','D','E',width=110)
                        self.buttons['NEW'] = ui.Button('NEW',clicked_fn=lambda:requests.request('NEW'))
                    self.progress = ui.Label('BASELINE',height=54,word_wrap=True)
                    with ui.HStack(height=28,spacing=6):
                        self.replay_frame = ui.Frame()
                        self.buttons['REF'] = ui.Button('REF',width=45,clicked_fn=lambda:requests.request('REF'))
                        self.buttons['DEL'] = ui.Button('DEL',width=45,clicked_fn=lambda:requests.request('DEL'))
                        self.buttons['UND'] = ui.Button('UND',width=45,clicked_fn=lambda:requests.request('UND'))
                    with ui.HStack(height=28,spacing=6):
                        for name in ('RPL','PAU','STP'):
                            self.buttons[name] = ui.Button(name,clicked_fn=lambda n=name:requests.request(n))
                        self.speed = ui.ComboBox(0,'1x','0.5x','2x','3x',width=65)
                    self.workflow_status = ui.Label('TEL | NEW / RPL',height=30,word_wrap=True)
                self.status = ui.Label('TP OFF',height=46 if workflow else 88,word_wrap=True)
                self.saved = ui.Label('',height=32 if workflow else 50,word_wrap=True)
                ui.Label('1 LA  |  2 RA  |  3 LH  |  4 RH',height=22)
                ui.Label('RST -> TP / LA / RA / LH / RH / REC OFF',height=22)
        self.interface = carb.input.acquire_input_interface()
        self.keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        def on_key(event):
            # Consume only keypad edges. Top-row digits remain available to Kit.
            name = getattr(event.input, 'name', None)
            if name is None:  # IME text events are strings, not physical keys.
                return True
            used = requests.key(name,event.type.name)
            return not used
        self.subscription = self.interface.subscribe_to_keyboard_events(self.keyboard,on_key)

    def outcome_value(self):
        index = self.outcome.model.get_item_value_model().as_int
        return (None,'success','failure','discard')[index]

    def refresh(self, state, message, saved):
        import omni.ui as ui
        colors={'OFF':ui.color('#3d454e'),'ON':ui.color('#26764b'),
                'WAIT':ui.color('#927019'),'REC':ui.color('#b83838')}
        for name,button in self.buttons.items():
            if name not in (*CHANNELS, 'TP', 'REC', 'RST'):
                continue
            if name=='RST':
                button.text='RST';button.style={'Button':{'background_color':ui.color('#6d4050')}}
                continue
            status=state[name]
            prefix=str(list(CHANNELS).index(name)+1)+' ' if name in CHANNELS else ''
            button.text=prefix+name+' '+status
            button.style={'Button':{'background_color':colors['REC' if name=='REC' and status=='ON' else status]}}
            button.enabled=name=='TP' or state['TP']=='ON'
        self.ip.enabled=state['TP']=='OFF'
        self.status.text=message
        self.saved.text=saved

    def workflow_values(self):
        return dict(profile=('AUTO','A','B','C','D','E')[self.profile.model.get_item_value_model().as_int],
                    selected=self.replay_combo.model.get_item_value_model().as_int if self.replay_combo else 0,
                    speed=(1., .5, 2., 3.)[self.speed.model.get_item_value_model().as_int])

    def refresh_workflow(self, workflow, recording):
        if not self.workflow_enabled:
            return
        import omni.ui as ui
        entries = workflow['replay_entries']
        paths = [(e['path'], e['label']) for e in entries]
        if paths != self.entry_paths:
            self.entry_paths = paths
            with self.replay_frame:
                self.replay_combo = ui.ComboBox(workflow['selected'], *([e['label'] for e in entries] or ['--']))
        busy = workflow['mode'] != 'TEL'
        self.profile.enabled = not busy and not recording
        self.replay_combo.enabled = not busy and not recording
        self.speed.enabled = not recording
        campaign = workflow['campaign']
        profile = self.workflow_values()['profile']
        remaining = (sum(campaign['remaining'].values()) if profile == 'AUTO'
                     else campaign['remaining'][profile]) if campaign else 0
        self.buttons['NEW'].enabled = remaining > 0 and not busy and not recording
        self.buttons['REF'].enabled = not busy and not recording
        self.buttons['DEL'].enabled = bool(entries) and not busy and not recording
        self.buttons['UND'].enabled = workflow.get('can_undo',False) and not busy and not recording
        confirming = workflow.get('delete_pending',False)
        self.buttons['DEL'].text = 'DEL?' if confirming else 'DEL'
        self.buttons['DEL'].style={'Button':{'background_color':ui.color('#b83838' if confirming else '#3d454e')}}
        selected = self.workflow_values()['selected']
        replayable = bool(entries) and selected < len(entries) and entries[selected]['has_snapshot'] and entries[selected]['status']=='COMPLETE'
        self.buttons['RPL'].enabled = replayable and not recording and (
            not busy or workflow['mode'] == 'RPL' and not workflow['replay_running'])
        self.buttons['PAU'].enabled = workflow['mode'] == 'RPL' and not workflow['replay']['completed'] and not workflow['replay'].get('stopped')
        self.buttons['STP'].enabled = workflow['mode'] == 'RPL'
        self.buttons['PAU'].text = 'PAU '+('ON' if workflow['paused'] else 'OFF')
        for name, on, color in (
                ('NEW',workflow['mode']=='PREP','#927019'),
                ('RPL',workflow['replay_running'],'#26764b'),
                ('PAU',workflow['paused'],'#927019')):
            self.buttons[name].style={'Button':{'background_color':ui.color(color if on else '#3d454e')}}
        if busy:
            for name in ('TP','LA','RA','LH','RH','REC'):
                self.buttons[name].enabled = False
        if campaign:
            counts = ' | '.join(f"{g} {campaign['groups'][g]}/{campaign['quotas'][g]}" for g in 'ABCDE')
            next_case = campaign['next_auto']
            next_text = f"{next_case['profile']}/{next_case['case_id']}" if next_case else 'DONE'
            self.progress.text = (f"OK {campaign['accepted']}/{campaign['total']} | "
                                  f"CUR {workflow['case_id'] or '-'} | AUTO {next_text}\n{counts}")
        else:
            self.progress.text = '-'
        self.workflow_status.text = workflow['mode']+' | '+workflow['message']
        if workflow['replay']:
            r = workflow['replay']
            self.workflow_status.text += f" | {r['steps']}/{r['total']}"

    def close(self):
        self.interface.unsubscribe_to_keyboard_events(self.keyboard,self.subscription)
        self.window.visible=False
