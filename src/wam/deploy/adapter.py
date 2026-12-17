"""Named observations and absolute grouped actions shared with the runtime."""
import numpy as np
from wam.brainco.metadata import GROUPS


def observation_state(observation, contract):
    pieces = []
    for group in GROUPS:
        expected = contract['required_joint_groups'][group]
        current = observation.get('joint_groups', {}).get(group)
        if not isinstance(current, dict):
            raise ValueError(f'Missing joint group {group}')
        names = current.get('names')
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
            raise ValueError(f'Invalid/duplicate names in {group}')
        values = np.asarray(current.get('positions'), np.float32)
        if values.shape != (len(names),) or not np.isfinite(values).all():
            raise ValueError(f'Invalid/nonfinite positions in {group}')
        idx = {n: i for i, n in enumerate(names)}
        if set(expected) - idx.keys():
            raise ValueError(f'Missing required names in {group}')
        pieces.append(values[[idx[n] for n in expected]])
    return np.concatenate(pieces)


def observation_images(observation, contract):
    images = []
    for key in contract['required_cameras']:
        image = np.asarray(observation.get('images', {}).get(key))
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) <= 0:
            raise ValueError(f'{key} must be RGB uint8 HWC')
        images.append(image)
    return images


def group_actions(actions, contract):
    values = np.asarray(actions)
    if values.shape != (contract['chunk_steps'], 56) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('Actions must be finite float32 [32,56] absolute positions')
    result, offset = {}, 0
    for group in GROUPS:
        width = len(contract['output_joint_groups'][group])
        result[group] = np.ascontiguousarray(values[:, offset:offset + width])
        offset += width
    return result
