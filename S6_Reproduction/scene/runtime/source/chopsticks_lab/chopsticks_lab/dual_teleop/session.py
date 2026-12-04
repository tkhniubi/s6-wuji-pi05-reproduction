"""Local simulation-only control mailbox. No ROS, SDK, shell or device access."""
import json
import os
from pathlib import Path
import time
import uuid

COMMANDS = {'status', 'tracker-start', 'tracker-stop', 'hands-enable', 'hands-pause',
            'record-start', 'record-stop', 'reset', 'shutdown', 'panel-action', 'panel-key', 'panel-options'}


def create_output_directory(requested, *, auto_suffix=False):
    """Atomically create a new run. Existing runs are never reused or erased."""
    from datetime import datetime
    path = Path(requested).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(20):
        candidate = path if attempt == 0 else path.with_name(
            path.name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:6])
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            if not auto_suffix: raise
    raise FileExistsError('could not allocate a unique session directory')


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    temp.replace(path)


def process_start(pid):
    # Disambiguate a reused PID. Everything is local to the current Linux host.
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]


class SessionServer:
    def __init__(self, root):
        self.root = Path(root)
        self.requests = self.root/'session_control/requests'
        self.responses = self.root/'session_control/responses'
        self.requests.mkdir(parents=True)
        self.responses.mkdir()
        self.identity = dict(schema='dual_sim_session.v1', session_id=uuid.uuid4().hex,
                             pid=os.getpid(), process_start=process_start(os.getpid()),
                             simulation_only=True)

    def publish(self, status, lifecycle='RUNNING'):
        atomic_json(self.root/'session.json', dict(self.identity, lifecycle=lifecycle,
                    updated_monotonic_s=time.monotonic(), status=status))

    def drain(self, handler):
        for path in sorted(self.requests.glob('*.json'), key=lambda p: (p.stat().st_mtime_ns,p.name))[:16]:
            # Never execute payload text or accept arbitrary filesystem targets.
            try:
                if path.stat().st_size > 16384: raise ValueError('oversized request')
                value = json.loads(path.read_text())
                if value.get('session_id') != self.identity['session_id']:
                    raise ValueError('session mismatch')
                if not 0 <= time.monotonic()-value['created_monotonic_s'] < 45:
                    raise ValueError('expired request; operation was not executed')
                if value.get('command') not in COMMANDS: raise ValueError('unsupported command')
                result = dict(ok=True, result=handler(value['command'], value.get('arguments', {})))
            except Exception as exc:
                result = dict(ok=False, error=str(exc))
            atomic_json(self.responses/path.name, result)
            path.unlink()


def request(root, command, arguments=None, timeout=50.):
    if command not in COMMANDS: raise ValueError('unsupported command')
    root = Path(root).resolve()
    state = json.loads((root/'session.json').read_text())
    if state.get('simulation_only') is not True or state.get('lifecycle') != 'RUNNING':
        raise ValueError('simulation session is not running')
    if process_start(state['pid']) != state['process_start']:
        raise ValueError('simulator process was replaced; choose a new session')
    name = uuid.uuid4().hex+'.json'
    pending = root/'session_control/requests'/name
    response = root/'session_control/responses'/name
    atomic_json(pending, dict(session_id=state['session_id'], command=command,
                created_monotonic_s=time.monotonic(), arguments=arguments or {}))
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if response.exists():
            value = json.loads(response.read_text())
            if not value['ok']: raise RuntimeError(value['error'])
            return value['result']
        time.sleep(.05)
    raise TimeoutError('No acknowledgement. Inspect session.json and simulator terminal before retrying; '
                       'the request may have executed. Do not assume a timeout cancelled it.')
