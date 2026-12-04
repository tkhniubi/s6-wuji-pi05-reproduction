"""Install one owned cron line, preserving other account entries; no system changes."""
import subprocess
from common import ROOT,EXP,SETTINGS,read,write,event
from controller import MARKER,command

result=subprocess.run(['/usr/bin/crontab','-l'],capture_output=True,text=True)
assert result.returncode==0 or 'no crontab' in result.stderr
before=result.stdout if result.returncode==0 else ''
backup=EXP/'records/crontab_before_install.txt'
if not backup.exists():
    backup.write_text(before)
interval=read(SETTINGS)['monitor_poll_seconds']
schedule={60:'* * * * *',3600:'0 * * * *'}[interval]
line=(f'{schedule} /usr/bin/python3 -I {ROOT}/config/tkh-shell.py -- '
      f'/usr/bin/python3 {EXP}/tools/controller.py >> {EXP}/logs/controller.log 2>&1 {MARKER}')
unrelated=[s for s in before.splitlines() if MARKER not in s]
candidate='\n'.join([*unrelated,line])+'\n'
path=EXP/'records/crontab_installed.txt'
path.write_text(candidate)
command(['/usr/bin/crontab',path])
installed=command(['/usr/bin/crontab','-l'])
assert installed==candidate
event('schedule_installed',cron_line=line,
      interval_seconds=interval,
      note='Cron cadence follows monitor_poll_seconds; dataset scan retains its own deadline. No GPU reserved.')
