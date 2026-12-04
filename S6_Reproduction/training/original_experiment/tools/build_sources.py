"""Reproduce isolated adaptations from previously validated local sources. No ML imports."""
import hashlib
import shutil
from common import ROOT, EXP, write, sha


def replace(source, old, new):
    assert old in source, ('Source changed; adaptation anchor missing', old[:100])
    return source.replace(old,new)


def main():
    for name in ['logs','records','act/tools','act/assets','act/cache','act/runs','pi05/tools','pi05/assets','pi05/checkpoints']:
        (EXP/name).mkdir(parents=True,exist_ok=True)
    old=ROOT/'experiments/act'
    common=(old/'tools/act_common.py').read_text()
    common=replace(common,"ROOT = ACT.parents[1]",f"ROOT = Path({str(ROOT)!r})\nENVROOT = ROOT / 'experiments/act'\nEXPERIMENT = ACT.parent")
    common=replace(common,"CACHE = ACT / 'cache/data224_v1'","CACHE = Path(os.environ.get('TKH_300_ACT_CACHE', str(ACT / 'cache/data224_v1')))")
    common=replace(common,"ROOT / 'config/s6_split_v1.json'","EXPERIMENT / 'config/split.json'")
    common=replace(common,'SEED = 20261028','SEED = 20261101')
    for p in ["cache/torch/hub/checkpoints/resnet18-f37072fd.pth","uv.lock","records/environment.json","code/lerobot/lerobot/common/policies"]:
        common=replace(common,f"ACT / '{p}'",f"ENVROOT / '{p}'")
    common=replace(common,'torch.cuda.device_count() == 1',"torch.cuda.device_count() == json.loads((EXPERIMENT / 'config/settings.json').read_text())['gpus_per_job']")
    common=replace(common,'torch.cuda.get_device_properties(0)','torch.cuda.get_device_properties(torch.cuda.current_device())')
    common=replace(common,'# 123 episodes x 3 cameras: keep mappings open to avoid repeated',
        '# 300 episodes x 3 cameras; cap open mappings at 384 for file-descriptor limits.\n            # The staged tmpfs cache makes reopening cheap. Avoid repeated')
    (EXP/'act/tools/act_common.py').write_text(common)
    prep=(old/'tools/prepare_data.py').read_text()
    prep=replace(prep,'ROOT = ACT.parents[1]',f"ROOT = Path({str(ROOT)!r})\nEXPERIMENT = ACT.parent")
    prep=replace(prep,"s6_sorting_20261026_141506","s6_sorting_300_20261101")
    prep=replace(prep,"ROOT / 'config/s6_split_v1.json'","EXPERIMENT / 'config/split.json'")
    prep=replace(prep,"EXPECTED_SPLIT = 'fad4166b2206f7278ee269ebb8a7034751ec911427b612e668390b5ea2d414d5'","EXPECTED_SPLIT = hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest()")
    prep=replace(prep,"len(split['train']) == 103","len(split['train']) == 280")
    prep=replace(prep,'count == 146625',"count == split['counts']['train']['frames']")
    prep=replace(prep,"'train_frames': 146625","'train_frames': split['counts']['train']['frames']")
    prep=replace(prep,"'val_frames': 29659","'val_frames': split['counts']['val']['frames']")
    prep=replace(prep,"ACT / 'records/data_preparation.json'","EXPERIMENT / 'records/act_data_preparation.json'")
    prep=replace(prep,"CACHE = ACT / 'cache/data224_v1'", "CACHE = ACT / 'cache/data224_v1'\nINFO = json.loads((DATA / 'meta/info.json').read_text())")
    prep=replace(prep,"parquet = DATA / f'data/chunk-000/episode_{index:06d}.parquet'", "parquet = DATA / INFO['data_path'].format(episode_index=index, episode_chunk=index//INFO['chunks_size'])")
    prep=replace(prep,"source = DATA / 'videos/chunk-000' / key / f'episode_{index:06d}.mp4'", "source = DATA / INFO['video_path'].format(episode_index=index, episode_chunk=index//INFO['chunks_size'], video_key=key)")
    (EXP/'act/tools/prepare_data.py').write_text(prep)
    stage=(ROOT/'config/stage_s6_act_local_cache.py').read_text()
    stage=replace(stage,"ACT = ROOT / 'experiments/act'", f"ACT = Path({str(EXP / 'act')!r})")
    stage=replace(stage,"len(manifest['episodes']) == 123", "len(manifest['episodes']) == 300")
    stage=replace(stage,"'episodes': 123", "'episodes': 300")
    stage=replace(stage,"assert int(os.environ['SLURM_MEM_PER_NODE']) >= 128 * 1024", "assert int(os.environ['SLURM_MEM_PER_NODE'])*2**20 >= total_bytes + 64*2**30, 'Cache plus 64GiB headroom exceeds job memory'")
    stage=replace(stage,"(ACT / f'records/local_cache_{job}.json')", "(ACT.parent / f'records/local_cache_{job}.json')")
    (EXP/'tools/stage_act_cache.py').write_text(stage)
    trainer=(ROOT/'code/wuji-openpi/scripts/train.py').read_text()
    trainer=replace(trainer,'"pi05_s6_right27_v1"','"pi05_s6_300_v1"')
    trainer=replace(trainer,'jax.device_count() != 4','jax.device_count() != config.fsdp_devices')
    trainer=replace(trainer,'raise RuntimeError("This S6 training run requires exactly four allocated GPUs in one process.")','raise RuntimeError(f"This S6 run requires exactly {config.fsdp_devices} allocated GPUs in one process.")')
    trainer=replace(trainer,'    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)\n','    from common import write as write_runtime\n    write_runtime(config.checkpoint_dir / "gpu_runtime.json", dict(\n        status="PASS", gpu_count=jax.device_count(), process_count=jax.process_count(),\n        fsdp_devices=config.fsdp_devices, global_batch=config.batch_size,\n        local_batch=config.batch_size // jax.device_count(),\n        devices=[str(d) for d in jax.devices()], job_id=os.environ["SLURM_JOB_ID"]))\n    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)\n')
    trainer=replace(trainer,'    evaluate = None\n','    evaluate = None\n    from pi_best import BestCheckpoint\n    best_keeper = BestCheckpoint(config, data_loader)\n')
    trainer=replace(trainer,'            evaluate(train_state)\n','            validation = evaluate(train_state)\n            best_keeper.consider(train_state, validation)\n')
    trainer=replace(trainer,'            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, checkpoint_step)\n',
        '            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, checkpoint_step)\n            best_keeper.latest_saved(checkpoint_manager, checkpoint_step)\n')
    trainer=replace(trainer,'    checkpoint_manager.wait_until_finished()\n','    checkpoint_manager.wait_until_finished()\n    best_keeper.finish()\n')
    (EXP/'pi05/tools/train.py').write_text(trainer)
    check=(ROOT/'config/check_s6_data.py').read_text()
    check=replace(check,"'pi05_s6_right27_v1'","'pi05_s6_300_v1'")
    check=replace(check,"ROOT / f'records/s6_data_check_{suffix}.json'",f"Path({str(EXP)!r}) / f'records/pi05_data_check_{{suffix}}.json'")
    (EXP/'pi05/tools/check_data.py').write_text(check)
    shutil.copy2(ROOT/'code/wuji-openpi/scripts/compute_norm_stats.py', EXP/'pi05/tools/compute_norm_stats.py')
    assets=(ROOT/'config/verify_s6_assets.py').read_text()
    assets=replace(assets,"ROOT / 'records/verified_assets.json'", f"Path({str(EXP)!r}) / 'records/verified_assets.json'")
    (EXP/'pi05/tools/verify_assets.py').write_text(assets)
    sources={str(p.relative_to(EXP)):sha(p) for d in ['act/tools','pi05/tools','tools','config']
             for p in sorted((EXP/d).glob('*')) if p.is_file() and p.suffix in ['.py','.json','.sbatch','.sh']}
    write(EXP/'records/generated_sources.json',sources)
    print('PASS isolated source construction: '+str(len(sources))+' files')


if __name__=='__main__':
    main()
