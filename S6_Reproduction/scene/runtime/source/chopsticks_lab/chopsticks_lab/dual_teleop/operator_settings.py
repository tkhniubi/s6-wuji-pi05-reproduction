"""Read allowlisted settings from the latest committed shared records.

Fetch under the repository's owned lock; never modify its worktree, execute
instructions from documents, or replace missing values with invented addresses.
"""
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import time


def load_settings(project, *, refresh=True):
    path=Path(project)/'configs/teleop/dual_operator_panel.json'
    local=json.loads(path.read_text())
    if local.get('scope')!='SIMULATION_ONLY':raise ValueError('invalid console configuration scope')
    repo=Path(local['shared_repository'])
    warnings=[];fetched=False
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=repo,text=True,stderr=subprocess.PIPE,timeout=12).strip()
    if refresh:
        lock=None;owned=False
        try:
            lock=Path(git('rev-parse','--path-format=absolute','--git-path','project-context-write.lock'))
            lock.mkdir();owned=True
            (lock/'owner.json').write_text(json.dumps({'task':'simulation-config-read','pid':os.getpid(),'time':time.time()}))
            git('fetch','--quiet','--no-tags','origin','main');fetched=True
        except (OSError,subprocess.SubprocessError):
            warnings.append('remote refresh unavailable; using cached committed repository state')
        finally:
            if owned:
                (lock/'owner.json').unlink(missing_ok=True);lock.rmdir()
    sources=[];commit=None
    def read(rel):
        raw=git('show',commit+':'+rel)
        sources.append(dict(path=rel,sha256=hashlib.sha256(raw.encode()).hexdigest()))
        return json.loads(raw)
    result={k:local[k] for k in ('tracker_bind','tracker_port','glove_port','glove_python','camera_config')}
    result['source_ip']=''
    try:
        commit=git('rev-parse','FETCH_HEAD' if fetched else 'refs/remotes/origin/main')
        network=read('state/network-endpoints.json')
        result['source_ip']=str(ipaddress.IPv4Address(network['headset_wifi']['current_ipv4']))
        result['headset_observed_at']=network['headset_wifi'].get('current_verified_at')
        result['ubuntu_target_ip']=str(ipaddress.IPv4Address(network['ubuntu_wifi']['current_ipv4']))
        result['tracker_port']=int(network['ports']['custom_world_tracker_udp'])
        gloves=read('evidence/new-gloves-migration-20261014.json')
        result['gloves']={s:gloves['devices'][s]['serial'] for s in ('left','right')}
        result['sdk_version']=gloves['sdk_version_all_three_environments']
        # New, typed current-state entry supersedes historical evidence when present.
        try:current=read('state/dual-simulation-operator.json')
        except subprocess.CalledProcessError:current=None
        if current:
            if current.get('scope')!='SIMULATION_ONLY':raise ValueError('invalid shared console scope')
            result['glove_port']=int(current['glove_port'])
            result['gloves']=current['gloves']
            result['sdk_version']=current['sdk_version']
        for name in ('glove_port','tracker_port'):
            if not 1024<=result[name]<=65535:raise ValueError('invalid configured UDP port')
        from .glove_config import GLOVES, SDK_VERSION, BINDINGS, load_bindings, binding_metadata
        # A reviewed local replacement is explicit and simulation-only. Keep the
        # shared record as evidence; it must not silently rebind a new device.
        if local.get('glove_bindings_config'):
            binding_path=(Path(project)/local['glove_bindings_config']).resolve()
            if not binding_path.is_relative_to(Path(project).resolve()):
                raise ValueError('glove binding configuration must stay in this project')
            binding=load_bindings(binding_path)
            if binding != BINDINGS:
                raise ValueError('loaded adapter and configured glove bindings differ; restart the simulator')
            result['repository_gloves']=result['gloves']
            result['repository_sdk_version']=result['sdk_version']
            if result['gloves']!=GLOVES or result['sdk_version']!=SDK_VERSION:
                warnings.append('reviewed local simulation glove replacement overrides older shared glove record')
            result['gloves']=dict(GLOVES)
            result['sdk_version']=SDK_VERSION
            result['glove_binding']=binding_metadata()
        if result['gloves']!=GLOVES or result['sdk_version']!=SDK_VERSION:
            raise ValueError('repository glove binding/SDK differs from reviewed input adapter; update binding before TP')
    except (OSError,KeyError,ValueError,subprocess.SubprocessError) as exc:
        result['configuration_error']=str(exc)
        warnings.append('repository input configuration incomplete; TP requires correction')
    result.update(source_repository=str(repo),source_commit=commit,remote_refreshed=fetched,
        source_files=sources,local_config=str(path),warnings=warnings,
        address_scope='repository observation; not a fresh headset connectivity test')
    return result
