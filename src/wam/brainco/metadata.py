"""Resolve named hardware joints, never infer hardware from array positions."""
import hashlib
import json
from pathlib import Path
import numpy as np

GROUPS = ('left_arm', 'right_arm', 'left_hand', 'right_hand')
CAMERAS = tuple('observation.images.' + n for n in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'))
# BrainCo-specific use of the 80D model, not an assertion that the pretrained
# hand/EEF/waist semantics match Revo3. Preserve the pretrained arm joint slots;
# give each of 21 hand joints a distinct slot and a new embodiment identity.
SLOTS = {'left_arm': list(range(7)), 'right_arm': list(range(40, 47)),
         'left_hand': list(range(17, 38)), 'right_hand': list(range(57, 78))}
MAPPING_VERSION = 'brainco.revotron_revo3.absolute56.model80.v1'
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def digest(obj, omit=()):
    return hashlib.sha256(json.dumps({k: v for k, v in obj.items() if k not in omit},
        sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def group_of(name):
    for side in ('left', 'right'):
        if name.startswith(side + '_arm_joint') and name[len(side + '_arm_joint'):].isdigit():
            return side + '_arm'
        if name.startswith(side + '_') and name.endswith('_joint'):
            return side + '_hand'
    return None


def resolve_interface(root, groups=GROUPS):
    info = read_json(Path(root) / 'meta/info.json')
    if info.get('codebase_version') != 'v2.1' or tuple(groups) != GROUPS:
        raise ValueError('This recipe requires LeRobot v2.1 and all four Revotron/Revo3 groups')
    names = {}
    for key in ('observation.state', 'action'):
        f = info['features'][key]
        ns = f.get('names')
        if not isinstance(ns, list) or not all(isinstance(n, str) and n for n in ns):
            raise ValueError(f'{key} requires explicit joint names')
        if f['shape'] != [len(ns)] or len(set(ns)) != len(ns) or f['dtype'] != 'float32':
            raise ValueError(f'{key} shape/dtype/names mismatch or duplicate names')
        names[key] = ns
    grouped = {g: [n for n in names['observation.state'] if group_of(n) == g] for g in GROUPS}
    if [len(grouped[g]) for g in GROUPS] != [7, 7, 21, 21]:
        raise ValueError('Expected named Revotron/Revo3 7+7+21+21 joints')
    for side in ('left', 'right'):
        if set(grouped[side + '_arm']) != {f'{side}_arm_joint{i}' for i in range(1, 8)}:
            raise ValueError('Unsupported arm joint names')
        expected = {f'{side}_{finger}_{joint}_joint' for finger in ('little', 'ring', 'middle', 'index')
                    for joint in ('MPR', 'MCP', 'PIP', 'DIP')}
        expected |= {f'{side}_thumb_{joint}_joint' for joint in ('MCP', 'PIP', 'DIP', 'CMP', 'CMR')}
        if set(grouped[side + '_hand']) != expected:
            raise ValueError('Unsupported Revo3 hand joint names')
    selected = [n for g in GROUPS for n in grouped[g]]
    action_selected = [n for n in names['action'] if group_of(n) is not None]
    if set(action_selected) != set(selected):
        raise ValueError('State/action hardware names differ')
    if not np.isfinite(info['fps']) or float(info['fps']) <= 0:
        raise ValueError('Invalid dataset fps')
    for key in CAMERAS:
        f = info['features'].get(key, {})
        if f.get('dtype') != 'video' or len(f.get('shape', [])) != 3 or f['shape'][-1] != 3:
            raise ValueError(f'Missing RGB video camera {key}')
    # Arm slots are anatomical joint1..7, independent of metadata ordering.
    slots = []
    for g in GROUPS:
        ordered = sorted(grouped[g], key=lambda n: int(n.rsplit('joint', 1)[1])) if g.endswith('arm') else sorted(grouped[g])
        lookup = dict(zip(ordered, SLOTS[g]))
        slots.extend(lookup[n] for n in grouped[g])
    result = {'groups': grouped, 'names': selected, 'cameras': list(CAMERAS), 'fps': float(info['fps']),
              'state_indices': [names['observation.state'].index(n) for n in selected],
              'action_indices': [names['action'].index(n) for n in selected],
              'raw_state_width': len(names['observation.state']), 'raw_action_width': len(names['action']),
              'canonical_slots': slots, 'mapping_version': MAPPING_VERSION,
              'mapping_by_name': dict(zip(selected, slots)), 'action_semantics': 'absolute_joint_position'}
    return result


def validate_interface(interface):
    if interface.get('mapping_version') != MAPPING_VERSION or list(interface['groups']) != list(GROUPS):
        raise ValueError('Invalid BrainCo mapping version/group order')
    names = [n for g in GROUPS for n in interface['groups'][g]]
    if names != interface['names'] or len(names) != 56 or len(set(names)) != 56:
        raise ValueError('Invalid mapped names')
    slots = interface['canonical_slots']
    if len(slots) != 56 or len(set(slots)) != 56 or any(type(i) is not int or not 0 <= i < 80 for i in slots):
        raise ValueError('Invalid canonical slots')
    if interface['mapping_by_name'] != dict(zip(names, slots)) or interface['cameras'] != list(CAMERAS):
        raise ValueError('Mapping/camera identity mismatch')


def project(values, interface):
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1] != 56 or not np.isfinite(values).all():
        raise ValueError('Expected finite 56D joint values')
    out = np.zeros((*values.shape[:-1], 80), np.float32)
    out[..., interface['canonical_slots']] = values
    return out


def unproject(values, interface):
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1] != 80 or not np.isfinite(values).all():
        raise ValueError('Expected finite canonical80 values')
    return values[..., interface['canonical_slots']]


def dimension_pad(interface):
    mask = np.ones(80, dtype=bool)
    mask[interface['canonical_slots']] = False
    return mask
