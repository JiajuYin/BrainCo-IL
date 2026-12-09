"""LeRobot 2.1 preparation and current/future Joint96 windows (CPU only)."""
from bisect import bisect_right
from pathlib import Path
import json
import os
import tempfile
import numpy as np
from .metadata import (GROUPS, PROMPT, digest, file_hash, read_json, write_json,
                       resolve_interface, validate_interface, project, dimension_pad)


def normalize(values, stats, kind):
    x = np.asarray(values, np.float32)
    s = stats[kind]
    result = (x - np.asarray(s['mean'], np.float32)) / np.asarray(s['scale'], np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite normalized joint values')
    return result


def unnormalize(values, stats, kind='action'):
    s = stats[kind]
    result = np.asarray(values, np.float32) * np.asarray(s['scale'], np.float32) + np.asarray(s['mean'], np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite absolute joint values')
    return result


def load_package(root, verify=True):
    root = Path(root)
    p = read_json(root / 'package.json')
    if p.get('schema') != 'phoenix.brainco.data.v1' or p.get('sha256') != digest(p, ('sha256',)):
        raise ValueError('Invalid or modified BrainCo package')
    validate_interface(p['interface'])
    if verify:
        for name, sha in p['files'].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or file_hash(path) != sha:
                raise ValueError(f'Missing/modified package file: {name}')
    return p


def verify_sources(package_root):
    package = load_package(package_root)
    root = Path(package['dataset_root']).resolve()
    sources = read_json(Path(package_root) / 'sources.json')
    for name, expected in sources.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != expected['bytes'] or file_hash(path) != expected['sha256']:
            raise ValueError(f'Original dataset changed since preparation: {name}')
    return len(sources)


def prepare_dataset(dataset, output, groups=GROUPS):
    """Each frame is kept once. Statistics use raw frames, not overlapping chunks."""
    import pyarrow.parquet as pq
    root, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    interface = resolve_interface(root, groups)
    info = read_json(root / 'meta/info.json')
    tasks = [json.loads(l) for l in (root / 'meta/tasks.jsonl').read_text().splitlines() if l.strip()]
    task_map = {int(t['task_index']): str(t['task']) for t in tasks}
    if len(task_map) != len(tasks) or any(not s.strip() for s in task_map.values()):
        raise ValueError('Invalid task metadata')
    episodes = [json.loads(l) for l in (root / 'meta/episodes.jsonl').read_text().splitlines() if l.strip()]
    episodes.sort(key=lambda e: int(e['episode_index']))
    if len(episodes) != info['total_episodes'] or len({e['episode_index'] for e in episodes}) != len(episodes):
        raise ValueError('Episode count mismatch')
    states, actions, task_indices, catalog, sources = [], [], [], [], {}
    for p in sorted((root / 'meta').glob('*.json*')):
        sources[str(p.relative_to(root))] = {'sha256': file_hash(p), 'bytes': p.stat().st_size}
    cursor = 0
    for e in episodes:
        eid, length = int(e['episode_index']), int(e['length'])
        if length <= 0:
            raise ValueError('Empty episode')
        context = {'episode_index': eid, 'episode_chunk': eid // int(info.get('chunks_size', 1000))}
        rel = info['data_path'].format(**context)
        path = (root / rel).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Dataset path escapes root')
        table = pq.read_table(path).to_pydict()
        if len(table['frame_index']) != length or table['frame_index'] != list(range(length)):
            raise ValueError(f'Episode {eid} length/frame order mismatch')
        if set(table['episode_index']) != {eid}:
            raise ValueError('Wrong episode parquet')
        for field, dest, indices, width in [('observation.state', states, interface['state_indices'], interface['raw_state_width']),
                                             ('action', actions, interface['action_indices'], interface['raw_action_width'])]:
            arr = np.asarray(table[field], np.float32)
            if arr.shape != (length, width) or not np.isfinite(arr).all():
                raise ValueError(f'Invalid {field} in episode {eid}')
            dest.append(arr[:, indices])
        ti = np.asarray(table['task_index'], np.int64)
        if ti.shape != (length,) or any(int(x) not in task_map for x in ti):
            raise ValueError('Unknown per-frame task index')
        task_indices.append(ti)
        sources[rel] = {'sha256': file_hash(path), 'bytes': path.stat().st_size}
        videos = {}
        for camera in interface['cameras']:
            vr = info['video_path'].format(**context, video_key=camera)
            vp = (root / vr).resolve()
            if not vp.is_relative_to(root) or not vp.is_file():
                raise ValueError(f'Missing video {vp}')
            sources[vr] = {'sha256': file_hash(vp), 'bytes': vp.stat().st_size}
            videos[camera] = vr
        catalog.append({'episode_index': eid, 'start': cursor, 'length': length, 'videos': videos})
        cursor += length
    if cursor != info['total_frames'] or info.get('splits', {}).get('train') != f'0:{len(episodes)}':
        raise ValueError('Expected complete all-episode training split')
    state, action, task = np.concatenate(states), np.concatenate(actions), np.concatenate(task_indices)
    stats = {'schema': 'phoenix.brainco.zscore.v1', 'count': cursor, 'minimum_scale': 1e-6,
             'names': interface['names'], 'source_sha256': digest(sources)}
    for name, arr in [('state', state), ('action', action)]:
        std = arr.astype(np.float64).std(0)
        stats[name] = {'mean': arr.astype(np.float64).mean(0).tolist(), 'std': std.tolist(),
                       'scale': np.maximum(std, 1e-6).tolist()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=output.name + '.tmp-') as tmp:
        temp = Path(tmp)
        np.savez(temp / 'features.npz', state=state, action=action, task=task)
        write_json(temp / 'statistics.json', stats)
        write_json(temp / 'sources.json', sources)
        package = {'schema': 'phoenix.brainco.data.v1', 'dataset_root': str(root), 'interface': interface,
                   'episodes': catalog, 'frames': cursor, 'tasks': {str(k): v for k, v in task_map.items()}, 'prompt_template': PROMPT,
                   'window': {'action_horizon': 32, 'video_offsets': list(range(0, 33, 4)),
                              'tail': 'repeat_last_with_padding_masks', 'all_frame_starts': True},
                   'files': {n: file_hash(temp / n) for n in ('features.npz', 'statistics.json', 'sources.json')}}
        package['sha256'] = digest(package)
        write_json(temp / 'package.json', package)
        os.rename(temp, output)
    return load_package(output)


def resize_rgb(image):
    """Same deterministic aspect-preserving center crop for train and inference."""
    from PIL import Image
    arr = np.asarray(image)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3 or min(arr.shape[:2]) < 1:
        raise ValueError('Expected RGB uint8 HWC image')
    h, w = arr.shape[:2]
    scale = 256 / min(h, w)
    resized = Image.fromarray(arr).resize((max(256, round(w * scale)), max(256, round(h * scale))), Image.Resampling.BICUBIC)
    x, y = (resized.width - 256) // 2, (resized.height - 256) // 2
    return np.asarray(resized.crop((x, y, x + 256, y + 256))).copy()


def read_video_frames(path, indices, fps):
    """Decode by episode-local frame time, with an explicit alignment check."""
    import av
    indices = [int(x) for x in indices]
    wanted = sorted(set(indices))
    if not wanted or wanted[0] < 0:
        raise ValueError('Invalid video indices')
    found = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'SLICE'
        stream.codec_context.thread_count = 1
        origin = int(stream.start_time or 0)
        seek = origin + int(wanted[0] / fps / float(stream.time_base))
        container.seek(seek, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('Video frame has no presentation timestamp')
            pos = (frame.pts - origin) * float(stream.time_base) * fps
            index = round(pos)
            if abs(pos - index) > 0.1:
                raise ValueError('Video timestamp does not align with dataset fps')
            if index in wanted:
                found[index] = resize_rgb(frame.to_ndarray(format='rgb24'))
            if index >= wanted[-1]:
                break
    if set(found) != set(wanted):
        raise ValueError(f'Missing requested frames in {path}: {set(wanted) - set(found)}')
    return np.stack([found[i] for i in indices])


class BrainCoDataset:
    def __init__(self, package_root, text_cache, registry_path, is_training_set=True,
                 domain='brainco', pretrained_norm_stats=None, epoch_padding_multiple=1):
        import torch
        from wam.embodiment_registry import EmbodimentRegistry
        if domain != 'brainco':
            raise ValueError('BrainCo-only reader')
        self.root = Path(package_root)
        self.package = load_package(self.root)
        if type(epoch_padding_multiple) is not int or epoch_padding_multiple < 1:
            raise ValueError('epoch_padding_multiple must be a positive integer')
        self.epoch_length = ((self.package['frames'] + epoch_padding_multiple - 1) // epoch_padding_multiple) * epoch_padding_multiple
        self.interface = self.package['interface']
        self.stats = read_json(self.root / 'statistics.json')
        self.embodiment_registry = EmbodimentRegistry(registry_path)
        self.is_training_set = is_training_set
        self.text_cache = Path(text_cache)
        self.text_manifest = read_json(self.text_cache / 'manifest.json')
        if self.text_manifest['sha256'] != digest(self.text_manifest, ('sha256',)):
            raise ValueError('Modified text manifest')
        if self.text_manifest['package_sha256'] != self.package['sha256']:
            raise ValueError('Text/package identity mismatch')
        with np.load(self.root / 'features.npz', allow_pickle=False) as f:
            self.state, self.action, self.task = (f[n].copy() for n in ('state', 'action', 'task'))
        self.ends = [e['start'] + e['length'] for e in self.package['episodes']]
        self.text = {}
        for task, entry in self.text_manifest['tasks'].items():
            path = self.text_cache / entry['file']
            if file_hash(path) != entry['sha256']:
                raise ValueError('Modified text cache')
            obj = torch.load(path, map_location='cpu', weights_only=True)
            if obj['prompt'] != PROMPT.format(task=self.package['tasks'][task]):
                raise ValueError('Text prompt mismatch')
            c, m = obj['context'], obj['mask']
            if c.shape != (128, 4096) or m.shape != (128,) or m.dtype != torch.bool or not m.all() or not torch.isfinite(c).all():
                raise ValueError('Invalid T5 cache tensors')
            self.text[int(task)] = (c, m)

    def __len__(self):
        return self.epoch_length

    @property
    def sample_episode_ranges(self):
        return tuple((e['start'], e['start'] + e['length']) for e in self.package['episodes'])

    def __getitem__(self, index):
        import torch
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        sample_id = index
        index %= self.package['frames']
        episode = self.package['episodes'][bisect_right(self.ends, index)]
        local = index - episode['start']
        action_i = local + np.arange(32)
        video_i = local + np.arange(0, 33, 4)
        action_pad = action_i >= episode['length']
        image_pad = video_i >= episode['length']
        action_idx = episode['start'] + np.minimum(action_i, episode['length'] - 1)
        video_idx = np.minimum(video_i, episode['length'] - 1)
        # All three cameras use identical frame offsets; never sample another episode on error.
        videos = [read_video_frames(Path(self.package['dataset_root']) / episode['videos'][c], video_idx, self.interface['fps'])
                  for c in self.interface['cameras']]
        video = torch.from_numpy(np.stack(videos)).permute(0, 4, 1, 2, 3).float() / 127.5 - 1
        dims = dimension_pad(self.interface)
        valid = ~action_pad[:, None] & ~dims[None]
        action = project(normalize(self.action[action_idx], self.stats, 'action'), self.interface)
        action[~valid] = 0
        proprio = project(normalize(self.state[index:index+1], self.stats, 'state'), self.interface)
        context, mask = self.text[int(self.task[index])]
        return {'sample_id': sample_id, 'source_sample_id': index, 'video': video, 'camera_is_pad': torch.zeros(3, dtype=torch.bool),
                'action': torch.from_numpy(action), 'action_mask': torch.from_numpy(valid),
                'action_is_pad': torch.from_numpy(action_pad), 'action_dim_is_pad': torch.from_numpy(dims.copy()),
                'proprio': torch.from_numpy(proprio), 'proprio_dim_is_pad': torch.from_numpy(dims.copy()),
                'proprio_is_pad': torch.zeros(1, dtype=torch.bool), 'image_is_pad': torch.from_numpy(image_pad),
                'context': context.clone(), 'context_mask': mask.clone(),
                'prompt': PROMPT.format(task=self.package['tasks'][str(int(self.task[index]))]),
                'video_layout': 'latent_horizontal', 'video_view_names': 'main|left|right',
                'embodiment_id': torch.tensor(18, dtype=torch.long)}
