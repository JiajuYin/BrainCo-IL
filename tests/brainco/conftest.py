"""Tiny synthetic fixtures ONLY; never used as real training/model evidence."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import pyarrow as pa
import pyarrow.parquet as pq
import av
from wam.brainco.metadata import CAMERAS, PROMPT, digest, file_hash, write_json, read_json
from wam.brainco.data import prepare_dataset
from wam.brainco.training import activate_registry
from wam.brainco.config import REPO


@pytest.fixture
def prepared(tmp_path):
    data = tmp_path / 'raw'; (data / 'meta').mkdir(parents=True)
    names = []
    for side in ('left', 'right'):
        names.extend(f'{side}_arm_joint{i}' for i in range(1, 8))
    for side in ('left', 'right'):
        names.extend(f'{side}_{f}_{j}_joint' for f in ('little', 'ring', 'middle', 'index') for j in ('MPR', 'MCP', 'PIP', 'DIP'))
        names.extend(f'{side}_thumb_{j}_joint' for j in ('MCP', 'PIP', 'DIP', 'CMP', 'CMR'))
    raw_names = ['left_arm_x', *names, 'right_arm_qw']
    features = {k: {'dtype': 'float32', 'shape': [58], 'names': raw_names} for k in ('observation.state', 'action')}
    features.update({c: {'dtype': 'video', 'shape': [16, 24, 3], 'names': ['height', 'width', 'channels']} for c in CAMERAS})
    write_json(data / 'meta/info.json', {'codebase_version': 'v2.1', 'fps': 30, 'total_frames': 16,
        'total_episodes': 2, 'chunks_size': 1000, 'splits': {'train': '0:2'}, 'features': features,
        'data_path': 'data/episode_{episode_index:06d}.parquet',
        'video_path': 'videos/{video_key}/episode_{episode_index:06d}.mp4'})
    (data / 'meta/episodes.jsonl').write_text(''.join(json.dumps({'episode_index': i, 'length': 8}) + '\n' for i in range(2)))
    (data / 'meta/tasks.jsonl').write_text(json.dumps({'task_index': 0, 'task': 'Turn the bulb.'}) + '\n')
    rng = np.random.default_rng(1)
    for eid in range(2):
        arr = rng.normal(size=(8, 58)).astype('float32')
        arr[:, 35] = 0
        if eid == 1: arr[7, 35] = .01
        table = pa.table({'frame_index': list(range(8)), 'episode_index': [eid] * 8,
                         'task_index': [0] * 8, 'observation.state': arr.tolist(), 'action': (arr * .5).tolist()})
        (data / 'data').mkdir(exist_ok=True)
        pq.write_table(table, data / f'data/episode_{eid:06d}.parquet')
        for c in CAMERAS:
            path = data / f'videos/{c}/episode_{eid:06d}.mp4'; path.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(path), 'w') as container:
                stream = container.add_stream('libx264', rate=30); stream.width = 24; stream.height = 16; stream.pix_fmt = 'yuv420p'
                for f in range(8):
                    img = np.full((16, 24, 3), eid * 100 + f * 10, np.uint8)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(img, format='rgb24')): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
    root = tmp_path / 'prepared'; root.mkdir()
    package = prepare_dataset(data, root / 'data')
    registry = activate_registry(read_json(REPO / 'configs/embodiment_registry/local_robot37_arm18_capacity28_v1.json'))
    write_json(root / 'registry.json', registry)
    text = root / 'text'; text.mkdir()
    torch.save({'prompt': PROMPT.format(task='Turn the bulb.'), 'context': torch.zeros((128, 4096), dtype=torch.bfloat16),
                'mask': torch.ones(128, dtype=torch.bool)}, text / 'task_0.pt')
    manifest = {'schema': 'phoenix.brainco.text.v1', 'package_sha256': package['sha256'],
        'tasks': {'0': {'file': 'task_0.pt', 'sha256': file_hash(text / 'task_0.pt')}}, 'fixture': 'synthetic CPU unit test'}
    manifest['sha256'] = digest(manifest); write_json(text / 'manifest.json', manifest)
    assets = {}
    for key in ('pretrain', 'csvae', 'dino'):
        p = tmp_path / (key + '.pt'); p.write_bytes(b'synthetic-test-asset'); assets[key] = str(p)
    common = tmp_path / 'common'; vae = common / 'DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors'
    vae.parent.mkdir(parents=True); vae.write_bytes(b'synthetic-test-vae'); assets['common_root'] = str(common)
    experiment = {'schema_version': 1, 'base': 'phoenix_mwa',
        'experiment': {'name': 'synthetic_fixture', 'dataset': str(data), 'prepared': str(root), 'output': str(tmp_path / 'run')},
        'policy': {'groups': ['left_arm', 'right_arm', 'left_hand', 'right_hand'], 'action_horizon': 32},
        'training': {'epochs': 5, 'global_batch_size': 16, 'micro_batch_size': 1}, 'assets': assets}
    return root, package, experiment


@pytest.fixture
def exported(prepared, tmp_path):
    from wam.brainco.config import resolve_training
    from wam.brainco.artifacts import export_checkpoint
    root, package, experiment = prepared
    cfg = resolve_training(experiment, 4)
    weight = tmp_path / 'fixture.pt'
    torch.save({'step': 5, 'mot': {'synthetic': torch.zeros(2)},
        'joint96_metadata': {'soft_prompt': {'training_contract': {'package_sha256': package['sha256'], 'interface': package['interface']}}}}, weight)
    dest = export_checkpoint(weight, cfg, tmp_path / 'export', completed_updates=5)
    return dest, cfg
