"""Fixed held-out S6 checks and run provenance for the single-process JAX trainer."""
import dataclasses
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as _model
from openpi.training import data_loader
from openpi.training.s6_data import read_split


def append_metrics(config, record):
    record = {'recorded_at': datetime.now(timezone(timedelta(hours=8))).isoformat(), **record}
    with (config.checkpoint_dir / 'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')


def verify_resume_validation(config, record):
    history = [json.loads(line) for line in (config.checkpoint_dir / 'metrics.jsonl').read_text().splitlines()]
    previous = [row for row in history if row['event'] == 'validation'
                and row['completed_steps'] == record['completed_steps']]
    if not previous or not np.isclose(previous[-1]['flow_loss'], record['flow_loss'], rtol=1e-5, atol=1e-7):
        raise ValueError('Restored EMA validation differs from the saved checkpoint validation.')
    append_metrics(config, {'event': 'resume_consistency', 'completed_steps': record['completed_steps'],
                            'saved_flow_loss': previous[-1]['flow_loss'],
                            'restored_flow_loss': record['flow_loss'], 'status': 'PASS'})
    logging.info('PASS: restored EMA reproduces fixed validation at step %d', record['completed_steps'])


def save_provenance(config, dc, start_step):
    destination = config.checkpoint_dir / 'repro'
    destination.mkdir(parents=True, exist_ok=True)
    split_path = Path(dc.episode_split_path)
    norm_path = config.assets_dirs / dc.asset_id / 'norm_stats.json'
    contract = {
        'model': str(config.model), 'split_sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
        'norm_sha256': hashlib.sha256(norm_path.read_bytes()).hexdigest(),
        'optimizer': str(config.optimizer), 'lr_schedule': str(config.lr_schedule),
        'ema_decay': config.ema_decay, 'policy_metadata': config.policy_metadata,
    }
    previous = destination / 'contract.json'
    if previous.exists() and json.loads(previous.read_text()) != contract:
        raise ValueError('Resume contract differs in model, split, normalization or optimizer settings.')
    previous.write_text(json.dumps(contract, indent=2) + '\n')
    shutil.copy2(split_path, destination / split_path.name)
    shutil.copy2(norm_path, destination / 'norm_stats.json')
    tag = f"{os.environ.get('SLURM_JOB_ID', 'local')}_step{start_step}"
    (destination / f'config_{tag}.json').write_text(
        json.dumps(dataclasses.asdict(config), default=str, indent=2) + '\n')
    source = Path(__file__).resolve().parents[3]
    source_files = ['scripts/train.py', 'scripts/compute_norm_stats.py',
                    'src/openpi/training/config.py', 'src/openpi/training/data_loader.py',
                    'src/openpi/training/s6_data.py', 'src/openpi/training/s6_validation.py',
                    'src/openpi/policies/s6_policy.py', 'src/openpi/shared/download.py',
                    'src/openpi/models/model.py', 'src/openpi/models/tokenizer.py',
                    'src/openpi/models_pytorch/gemma_pytorch.py', 'uv.lock']
    hashes = {}
    for name in source_files:
        target = destination / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    (destination / f'source_sha256_{tag}.json').write_text(json.dumps(hashes, indent=2) + '\n')
    compatibility_record = source.parents[1] / 'records/lerobot_compatibility_patch.json'
    shutil.copy2(compatibility_record, destination / compatibility_record.name)
    append_metrics(config, {'event': 'start', 'completed_steps': start_step,
                            'job_id': os.environ.get('SLURM_JOB_ID'), **contract})


def make_evaluator(config, dc, state_sharding, data_sharding, replicated_sharding):
    """Use one midpoint from each of the 20 held-out cases with fixed noise."""
    val_config = dataclasses.replace(dc, episode_split='val')
    raw_dataset = data_loader.create_torch_dataset(val_config, config.model.action_horizon, config.model)
    transformed = data_loader.transform_dataset(raw_dataset, val_config)
    split = read_split(dc.episode_split_path, dc.dataset_root)
    lengths = {row['episode_index']: row['frames'] for row in split['episodes']}
    positions, offset = [], 0
    for episode in split['val']:
        length = lengths[episode]
        positions.append(offset + length // 2)
        offset += length
    batch_size = jax.device_count()
    if len(positions) % batch_size:
        raise ValueError('Validation case count must divide the evaluation batch size.')
    batches = []
    for start in range(0, len(positions), batch_size):
        indices = positions[start:start + batch_size]
        items = [transformed[i] for i in indices]
        valid = np.stack([~np.asarray(raw_dataset[i]['action_is_pad']) for i in indices])
        batch = data_loader._collate_fn(items)
        observation = _model.Observation.from_dict(batch)
        batches.append(jax.device_put((observation, batch['actions'], valid), data_sharding))

    def evaluation_step(state, batch, rng):
        params = state.params if state.ema_params is None else state.ema_params
        model = nnx.merge(state.model_def, params)
        model.eval()
        observation, actions, valid = batch
        loss = model.compute_loss(rng, observation, actions, train=False)
        return jnp.sum(jnp.where(valid, loss, 0)), jnp.sum(valid)

    compiled = jax.jit(evaluation_step,
                       in_shardings=(state_sharding, (data_sharding, data_sharding, data_sharding),
                                     replicated_sharding),
                       out_shardings=(replicated_sharding, replicated_sharding))

    def evaluate(state, *, event='validation'):
        total_loss, count = 0.0, 0
        for i, batch in enumerate(batches):
            values = jax.device_get(compiled(state, batch, jax.random.key(config.seed + 1000 + i)))
            total_loss += float(values[0])
            count += int(values[1])
        value = total_loss / count
        if not np.isfinite(value):
            raise FloatingPointError('Nonfinite held-out S6 flow loss.')
        record = {'event': event, 'completed_steps': int(state.step), 'flow_loss': value,
                  'cases': 20, 'samples': len(positions), 'valid_action_timesteps': count,
                  'sample_rule': 'one midpoint per held-out episode',
                  'parameters': 'EMA' if config.ema_decay is not None else 'train'}
        append_metrics(config, record)
        logging.info('S6 validation: %s', record)
        return record

    return evaluate
