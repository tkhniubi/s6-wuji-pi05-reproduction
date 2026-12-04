"""Print small human-readable state; never opens model checkpoints or dataset contents."""
from datetime import datetime
from common import EXP,SETTINGS,TZ,read

print('当前设置：',read(SETTINGS))
path=EXP/'records/state.json'
if path.exists():
    state=read(path)
    print('流程状态：',state['stage'])
    print('最近心跳：',read(EXP/'records/heartbeat.json') if (EXP/'records/heartbeat.json').exists() else '未记录')
    print('最近上传检查：',state.get('last_upload_check'))
    print('上传目录结果：',state.get('previous_snapshot'))
    if not state['jobs']:
        print('下次上传检查（最迟再加一分钟 cron 调度误差）：',datetime.fromtimestamp(state['next_upload_check'],TZ).isoformat())
    print('已提交作业：',state['jobs'])
    print('前2000步验收：',state['accepted'])
    print('各模型错误：',state.get('model_errors',{}))
    if state.get('error'):
        print('需要处理的错误：',state['error'])
else:
    print('控制器尚未初始化。')
