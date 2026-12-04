"""S6 full54 observations to right27 actions, with model padding handled downstream."""
import dataclasses

import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.policies import wuji_policy


def canonical_joint_names() -> tuple[str, ...]:
    names = []
    for side, hand in [('L', 'l'), ('R', 'r')]:
        names.extend(f'Joint{i}_{side}' for i in range(1, 8))
        names.extend(f'{hand}_thumb_{joint}' for joint in ['cmc_flex', 'cmc_abd', 'mcp', 'ip'])
        for finger in ['index_finger', 'middle_finger', 'ring_finger', 'pinky']:
            names.extend(f'{hand}_{finger}_{joint}' for joint in ['mcp_flex', 'mcp_abd', 'pip', 'dip'])
    return tuple(names)


def inference_repack() -> transforms.Group:
    """Real inference consumes observations and a prompt, with no ground-truth action field."""
    return transforms.Group(inputs=[transforms.RepackTransform({
        'observation/image': 'observation.images.stereo_right',
        'observation/left_wrist_image': 'observation.images.cam_left_wrist',
        'observation/right_wrist_image': 'observation.images.cam_right_wrist',
        'observation/state': 'observation.state',
        'prompt': 'prompt',
    })])


@dataclasses.dataclass(frozen=True)
class S6RightStateActions(transforms.DataTransformFn):
    """The same numerical selection is used by image inputs and statistics."""
    def __call__(self, data: dict) -> dict:
        result = dict(data)
        state = np.asarray(result['state'])
        if state.shape[-1] != 54:
            raise ValueError(f'S6 requires canonical full54 observations, got {state.shape}.')
        result['state'] = state[..., 27:54].copy()
        if 'actions' in result:
            actions = np.asarray(result['actions'])
            if actions.shape[-1] != 54:
                raise ValueError(f'S6 requires full54 targets before selection, got {actions.shape}.')
            result['actions'] = actions[..., 27:54].copy()
        return result


@dataclasses.dataclass(frozen=True)
class S6RightInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        return S6RightStateActions()(wuji_policy.WujiInputs(self.model_type)(data))


@dataclasses.dataclass(frozen=True)
class S6RightOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {'actions': np.asarray(data['actions'])[..., :27].copy()}
