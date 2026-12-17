import io
import json
import os
import struct
import subprocess
import sys
import copy
import numpy as np
import pytest
import yaml
from wam.deploy.protocol import send_frame, recv_frame
from wam.deploy.adapter import observation_state, observation_images, group_actions
from wam.brainco.artifacts import load_contract, load_artifacts, make_contract


class Fragmented(io.BytesIO):
    def read(self, n=-1): return super().read(min(n, 3))
    def write(self, b): return super().write(b[:7])


def test_protocol_partial_read_and_write():
    stream = Fragmented()
    arr = np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2]
    send_frame(stream, {'x': arr, 'empty': np.empty((0, 3), np.uint8), 'flag': np.bool_(True)})
    stream.seek(0); got = recv_frame(stream)
    np.testing.assert_array_equal(got['x'], arr)
    assert got['empty'].shape == (0, 3) and got['flag'] is True


@pytest.mark.parametrize('header', [b'logging!', struct.pack('!Q', 2**63)])
def test_stdout_pollution_rejected(header):
    with pytest.raises(ValueError): recv_frame(io.BytesIO(header))


@pytest.mark.parametrize('marker', [
    {'__ndarray_blob__': -1, 'dtype': '<f4', 'shape': [1]},
    {'__ndarray_blob__': 0, 'dtype': 'O', 'shape': [1]},
    {'__ndarray_blob__': 0, 'dtype': '<f4', 'shape': [-1]},
    {'__ndarray_blob__': 0, 'dtype': '<f4', 'shape': [999999999]},
])
def test_invalid_array_header(marker):
    head = json.dumps({'payload': {'x': marker}, 'blob_sizes': [4]}).encode()
    with pytest.raises(ValueError): recv_frame(io.BytesIO(struct.pack('!Q', len(head)) + head + b'0000'))


def observation(contract):
    return {'joint_groups': {g: {'names': ns, 'positions': np.arange(len(ns), dtype=np.float32)}
                            for g, ns in contract['required_joint_groups'].items()},
            'images': {c: np.zeros((16, 16, 3), np.uint8) for c in contract['required_cameras']}, 'task': 'Turn the bulb.'}


def test_reversed_named_adapter(prepared):
    _, p, _ = prepared; contract = make_contract(p['interface'], 'test')
    obs = observation(contract); expected = observation_state(obs, contract)
    for row in obs['joint_groups'].values():
        row['names'] = row['names'][::-1]; row['positions'] = row['positions'][::-1]
    np.testing.assert_array_equal(observation_state(obs, contract), expected)
    assert len(observation_images(obs, contract)) == 3
    grouped = group_actions(np.zeros((32, 56), np.float32), contract)
    assert [a.shape for a in grouped.values()] == [(32, 7), (32, 7), (32, 21), (32, 21)]


@pytest.mark.parametrize('bad', ['duplicate', 'missing', 'length', 'nan', 'image'])
def test_invalid_observation(prepared, bad):
    _, p, _ = prepared; c = make_contract(p['interface'], 'test'); obs = observation(c)
    row = obs['joint_groups']['left_arm']
    if bad == 'duplicate': row['names'] = [row['names'][0]] * 7
    if bad == 'missing': row['names'] = ['unknown'] + row['names'][1:]
    if bad == 'length': row['positions'] = row['positions'][:-1]
    if bad == 'nan': row['positions'][0] = np.nan
    if bad == 'image': obs['images'][c['required_cameras'][0]] = np.zeros((3, 16, 16), np.float32)
    with pytest.raises(ValueError):
        observation_state(obs, c); observation_images(obs, c)


@pytest.mark.parametrize('bad', ['shape', 'dtype', 'nan'])
def test_invalid_actions(prepared, bad):
    _, p, _ = prepared; c = make_contract(p['interface'], 'test')
    a = np.zeros((32, 56), np.float32)
    if bad == 'shape': a = a[:-1]
    if bad == 'dtype': a = a.astype(np.float64)
    if bad == 'nan': a[0, 0] = np.inf
    with pytest.raises(ValueError): group_actions(a, c)


def test_export_load_and_binding(exported):
    root, cfg = exported; generated, c = load_artifacts(root)
    assert generated['checkpoint_id'] == c['checkpoint_id'] == 'synthetic_fixture_step5'
    assert generated['training']['completed_updates'] == 5
    assert c['inference_strategies'] == ['standard']
    assert cfg['max_steps'] == 5 and cfg['gradient_accumulation_steps'] == 4


@pytest.mark.parametrize('kind', ['config', 'contract', 'weights', 'missing'])
def test_tampering_rejected(exported, kind):
    root, _ = exported
    if kind in ('config', 'contract'):
        path = root / ('train_config.yaml' if kind == 'config' else 'policy_contract.json')
        data = yaml.safe_load(path.read_text()); data['checkpoint_id'] = 'wrong'
        path.write_text(yaml.safe_dump(data) if kind == 'config' else json.dumps(data))
    if kind == 'weights': (root / 'params/model.pt').write_bytes(b'changed')
    if kind == 'missing': (root / 'params/model.pt').unlink()
    with pytest.raises(ValueError): load_artifacts(root)


def test_real_process_describe_close_without_torch(exported):
    root, _ = exported
    code = "import sys; from wam.deploy.policy_inferencer import main; assert 'torch' not in sys.modules; main(); assert 'torch' not in sys.modules"
    env = os.environ.copy(); env.pop('PYTHONPATH', None); env['CUDA_VISIBLE_DEVICES'] = ''
    p = subprocess.Popen([sys.executable, '-c', code, '--checkpoint', str(root)], cwd='/tmp', env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        send_frame(p.stdin, {'type': 'DESCRIBE'})
        c = recv_frame(p.stdout); assert c['type'] == 'CONTRACT' and c['contract'] == load_contract(root)
        send_frame(p.stdin, {'type': 'CLOSE'}); assert recv_frame(p.stdout) == {'type': 'CLOSED'}
        assert p.wait(timeout=15) == 0, p.stderr.read().decode()
    finally:
        if p.poll() is None: p.kill(); p.wait()


def test_protocol_load_infer_reset_and_errors_with_test_double(exported):
    from wam.deploy.policy_inferencer import serve
    root, _ = exported; contract = load_contract(root)
    class TestPolicy:
        def __init__(self, path): load_artifacts(path); self.counter = 0
        def reset(self): self.counter = 0
        def infer(self, obs):
            v = observation_state(obs, contract); self.counter += 1
            return group_actions(np.tile(v, (32, 1)).astype(np.float32), contract)
    requests = [{'type': 'INFER', 'request_id': 1}, {'type': 'LOAD', 'inference_config': {'strategy': 'rtc'}},
                {'type': 'LOAD'}, {'type': 'INFER', 'request_id': 42, 'observation': observation(contract)},
                {'type': 'RESET'}, {'type': 'CLOSE'}]
    inp, out = io.BytesIO(), io.BytesIO()
    for r in requests: send_frame(inp, r)
    inp.seek(0); serve(root, inp, out, policy_factory=TestPolicy); out.seek(0)
    replies = [recv_frame(out) for _ in requests]
    assert [r['type'] for r in replies] == ['ERROR', 'ERROR', 'READY', 'RESULT', 'RESET_DONE', 'CLOSED']
    assert replies[3]['request_id'] == 42 and replies[3]['contract_hash'] == contract['contract_hash']


def test_bad_batch_and_training_disabled_by_default(prepared):
    from wam.brainco.config import resolve_training
    _, _, e = prepared
    with pytest.raises(ValueError): resolve_training(e, 3)
    cfg = resolve_training(e, 2)
    assert cfg['gradient_accumulation_steps'] == 8
    assert cfg['model']['loss'] == {'lambda_video': 1.0, 'lambda_action': 1.0}
    assert cfg['model']['mot_checkpoint_mixed_attn'] is True
    assert cfg['save_every'] == 1
