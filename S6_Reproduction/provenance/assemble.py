import hashlib,json,shutil,subprocess,time
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]
B=OUT/'S6_Reproduction'
SRC=Path('/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference')
OLD=Path('/home/dm/Project/chopsticks/exports/tianji_wuji_s6_s8_scene_20261109')
REPO=Path('/home/dm/Project/GreatBay/Wuji_openai/Greatbay_wujiopenpi')
ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git','.venv','.env','*.local.json')
def tree(src,dst):
    shutil.copytree(src,dst,dirs_exist_ok=True,ignore=ignore,symlinks=False)
def cp(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def js(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

for name in ['runtime','vendor','environment','robot_reference']:
    print('COPY scene',name,flush=True);tree(OLD/name,B/'scene'/name)
# Use the actual S6 evaluated source, rather than accidentally inheriting the S8 prompt.
tree(SRC/'runtime/chopsticks/source',B/'scene/runtime/source')
# The portable configuration uses a redacted device identity, with identical geometry.
cp(OLD/'runtime/source/chopsticks_lab/chopsticks_lab/composite_config.py',B/'scene/runtime/source/chopsticks_lab/chopsticks_lab/composite_config.py')
tree(OLD/'fixtures/s6_sorting',B/'scene/fixtures/s6_sorting')
cp(OLD/'run_scene.sh',B/'scene/run_scene.sh')
cp(OLD/'scripts/scene.py',B/'scene/scripts/scene.py')
cp(OLD/'README.md',B/'provenance/upstream_scene_package_README.md')
cp(OLD/'SHA256SUMS',B/'provenance/upstream_scene_package_SHA256SUMS')
tree(SRC/'code/wuji-openpi',B/'model/code/wuji-openpi')
tree(SRC/'cache/openpi',B/'model/cache/openpi')
tree(SRC/'fixtures/validation20',B/'model/fixtures/validation20')
for name in ['model_bundle.json','training_settings.json','training_split.json','evaluation_frozen.json']:
    cp(SRC/'configs'/name,B/'model/configs'/name)
cp(SRC/'ops/serve_pi05.py',B/'model/ops/serve_pi05.py')
for f in ['training_settings.json','training_split.json','evaluation_frozen.json']:
    d=json.loads((B/'model/configs'/f).read_text())
    d['dataset_root']='data/lerobot/local/s6_sorting_300_20261101'
    js(B/'model/configs'/f,d)
# Preserve complete training source/configuration, including validation and norm conventions.
train=REPO/'analysis/2026-11-04_s6_300_two_gpu_training/experiments/s6_300_20261101'
for name in ['tools','config','docs']:
    if (train/name).is_dir():tree(train/name,B/'training/original_experiment'/name)
cp(SRC/'configs/training_split.json',B/'provenance/original_training_split.json')
cp(SRC/'configs/training_settings.json',B/'provenance/original_training_settings.json')
raw=SRC/'datasets/raw'
split=json.loads((SRC/'configs/evaluation_frozen.json').read_text())
for idx in split['val']:
    d=raw/f'episode_{idx:06d}'
    for n in ['episode_initial_state.json','scene_spec.json','replay_contract.json','trajectory_manifest.json','annotations.jsonl']:
        if (d/n).exists():cp(d/n,B/'evaluation/validation20'/d.name/n)
    if (d/'cameras/rig.json').exists():cp(d/'cameras/rig.json',B/'evaluation/validation20'/d.name/'cameras/rig.json')
run=SRC/'runs/20261104_235002_final40000_h8'
for n in ['RESULTS.md','COMMANDS.md','validation20_120s/summary.json']:
    if (run/n).exists():cp(run/n,B/'evaluation/historical_results'/Path(n).name)
for idx in [5,9,57]:
    f=run/'validation20_120s'/f'episode_{idx:06d}'/'cameras.mp4'
    if f.exists():cp(f,B/'evaluation/historical_results'/f'episode_{idx:06d}.mp4')
cp(Path('/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_best_inference/runs/20261104_235822_best3000_h8/CHECKPOINT_COMPARISON.md'),B/'evaluation/historical_results/CHECKPOINT_COMPARISON.md')
js(B/'provenance/assembly.json',dict(date='2026-12-04',task='s6_sorting',checkpoint_step=40000,
    archive_raw240_included=False,raw240_archive_bytes=387987134816,
    dataset_episodes=300,dataset_frames=570006,dataset_videos=900,
    source_runtime=str((SRC/'runtime/chopsticks').resolve()),portable_scene_base=str(OLD),
    hardware_commands=0,policy_runtime='S6 frozen runtime; not S8',
    source_modifications=['portable redacted model identity','portable launcher and dataset paths'],
    new_closed_loop_task_success_rate_measured=False))

# Copy with source checksums; never create mutable hard links to the originals.
bundle=json.loads((SRC/'configs/model_bundle.json').read_text())
for row in bundle['inventory']['files']:
    src=SRC/'checkpoints/final40000'/row['path'];dst=B/'model/checkpoints/final40000'/row['path']
    dst.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256()
    tmp=dst.with_name(dst.name+'.partial')
    with src.open('rb') as reader,tmp.open('wb') as writer:
        while chunk:=reader.read(8*1024*1024):h.update(chunk);writer.write(chunk)
    if h.hexdigest()!=row['sha256'] or tmp.stat().st_size!=row['bytes']:
        raise ValueError('Source checkpoint mismatch: '+row['path'])
    tmp.replace(dst)
    print('VERIFIED checkpoint',row['path'],flush=True)
js(OUT/'work/assembly_status.json',dict(status='PASS',files=len(bundle['inventory']['files']),bytes=bundle['inventory']['bytes'],finished=time.time()))
print('ASSEMBLY_PASS',flush=True)
