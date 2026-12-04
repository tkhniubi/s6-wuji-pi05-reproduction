"""Validated episode selection around the complete pinned LeRobot dataset."""
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

from openpi import transforms
from openpi.policies.s6_policy import S6RightInputs, S6RightStateActions, canonical_joint_names


class S6NumericDataset(LeRobotDataset):
    """Statistics only: retain all numerical queries and padding, omit video decoding."""

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict:
        return {}


def statistics_transforms(data_config):
    """Reuse configured right27 selection and delta transforms without RGB repacking."""
    if not isinstance(data_config.data_transforms.inputs[0], S6RightInputs):
        raise ValueError('Numeric statistics require the S6 right27 input contract.')
    return [
        transforms.RepackTransform({'state': 'observation.state', 'actions': 'action'}),
        S6RightStateActions(),
        *data_config.data_transforms.inputs[1:],
    ]


def read_split(path: str, dataset_root: str) -> dict:
    split = json.loads(Path(path).read_text())
    root = Path(dataset_root).resolve()
    if root != Path(split['dataset_root']).resolve():
        raise ValueError('Split belongs to another dataset root.')
    train, val = split['train'], split['val']
    if (len(train) != 103 or len(val) != 20 or len(set(train)) != 103 or len(set(val)) != 20
            or set(train) & set(val) or set(train) | set(val) != set(range(123))):
        raise ValueError('Expected disjoint, exhaustive 103/20 episode lists.')
    for name, expected in split['metadata_sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Dataset metadata changed: ' + name)
    metadata = json.loads((root / 'meta/info.json').read_text())
    for feature in ['observation.state', 'action']:
        if tuple(metadata['features'][feature]['names']) != canonical_joint_names():
            raise ValueError('Noncanonical joint order: ' + feature)
    return split


def select_episodes(dataset, split_path: str, split_name: str, dataset_root: str):
    split = read_split(split_path, dataset_root)
    if split_name not in ('train', 'val'):
        raise ValueError('Unknown split: ' + split_name)
    boundaries = dataset.episode_data_index
    intervals = [(int(boundaries['from'][i]), int(boundaries['to'][i])) for i in split[split_name]]
    indices = np.concatenate([np.arange(start, end, dtype=np.int64) for start, end in intervals])
    if len(indices) != split['counts'][split_name]['frames']:
        raise ValueError('Selected frame count does not match the split manifest.')
    logging.info('S6 split=%s episodes=%d frames=%d manifest=%s',
                 split_name, len(intervals), len(indices), hashlib.sha256(Path(split_path).read_bytes()).hexdigest())
    return torch.utils.data.Subset(dataset, indices.tolist())
