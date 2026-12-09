import copy
import numpy as np
import pytest
import torch
from wam.brainco.metadata import resolve_interface, project, unproject, read_json, write_json, dimension_pad
from wam.brainco.data import BrainCoDataset, normalize, unnormalize, load_package


def test_named_mapping_survives_metadata_reorder(prepared):
    root, package, e = prepared
    original = package['interface']
    path = root.parent / 'raw/meta/info.json'
    info = read_json(path)
    info['features']['observation.state']['names'].reverse()
    ns = info['features']['action']['names']; info['features']['action']['names'] = ns[9:] + ns[:9]
    write_json(path, info)
    changed = resolve_interface(root.parent / 'raw')
    assert original['mapping_by_name'] == changed['mapping_by_name']
    values = {n: i / 10 for i, n in enumerate(original['names'])}
    a = project(np.array([values[n] for n in original['names']]), original)
    b = project(np.array([values[n] for n in changed['names']]), changed)
    np.testing.assert_array_equal(a, b)
    assert dimension_pad(original).sum() == 24
    np.testing.assert_allclose(unproject(a, original), list(values.values()), atol=1e-6)


@pytest.mark.parametrize('corruption', ['duplicate', 'missing', 'shape', 'unknown_hand', 'camera'])
def test_bad_metadata_rejected(prepared, corruption):
    root, _, _ = prepared; path = root.parent / 'raw/meta/info.json'; info = read_json(path)
    f = info['features']['action']
    if corruption == 'duplicate': f['names'][2] = f['names'][1]
    if corruption == 'missing': f['names'].pop(1); f['shape'] = [57]
    if corruption == 'shape': f['shape'] = [1]
    if corruption == 'unknown_hand': info['features']['observation.state']['names'][20] = 'left_unknown_joint'
    if corruption == 'camera': del info['features']['observation.images.cam_head']
    write_json(path, info)
    with pytest.raises(ValueError): resolve_interface(root.parent / 'raw')


def test_all_starts_and_episode_tail(prepared):
    root, p, _ = prepared
    ds = BrainCoDataset(root / 'data', root / 'text', root / 'registry.json')
    assert len(ds) == 16
    assert ds.sample_episode_ranges == ((0, 8), (8, 16))
    for index in (0, 7, 8, 15):
        s = ds[index]
        assert s['video'].shape == (3, 3, 9, 256, 256)
        assert s['action'].shape == (32, 80)
        assert s['proprio'].shape == (1, 80)
        assert int(s['embodiment_id']) == 18
        assert s['action_mask'].sum() == min(32, 8-index%8) * 56
        assert not s['action'][~s['action_mask']].any()
        if index in (7, 15):
            assert s['image_is_pad'].sum() == 8
            assert torch.equal(s['video'][:, :, 0], s['video'][:, :, -1])
    assert ds[7]['video'].mean() < ds[8]['video'].mean()
    with pytest.raises(IndexError): ds[16]


def test_zscore_inverse_including_rare_motion(prepared):
    root, _, _ = prepared
    with np.load(root / 'data/features.npz') as f:
        stats = read_json(root / 'data/statistics.json')
        for key, kind in [('state', 'state'), ('action', 'action')]:
            x = f[key]; y = normalize(x, stats, kind)
            assert np.isfinite(y).all() and abs(y).max() < 10
            np.testing.assert_allclose(unnormalize(y, stats, kind), x, atol=2e-7)


def test_modified_package_file_rejected(prepared):
    root, _, _ = prepared
    (root / 'data/statistics.json').write_text('{}')
    with pytest.raises(ValueError, match='modified'): load_package(root / 'data')


def test_sampler_covers_five_complete_epochs(prepared):
    from wam.utils.samplers import ResumableEpochSampler
    root, _, _ = prepared
    ds = BrainCoDataset(root / 'data', root / 'text', root / 'registry.json')
    sampler = ResumableEpochSampler(ds, 42, 1, 4)
    histories = []
    for epoch in range(5):
        sampler.set_epoch_offset(epoch)
        ids = list(sampler); assert sorted(ids) == list(range(16)); histories.append(ids)
    assert histories[0] != histories[1]


def test_tail_video_loss_zero_and_default_stays_strict():
    from types import SimpleNamespace
    from wam.training.losses import _joint96_masked_mse, _joint96_temporal_valid_mask
    pred = torch.tensor([[[1., 2.]], [[3., 4.]]], requires_grad=True)
    valid = torch.tensor([[[True, True]], [[False, False]]])
    loss, _ = _joint96_masked_mse(pred, torch.zeros_like(pred), valid, torch.ones(2), name='video', allow_empty_samples=True)
    assert loss.item() == 1.25
    loss.backward(); assert torch.equal(pred.grad[1], torch.zeros_like(pred.grad[1]))
    with pytest.raises(ValueError): _joint96_masked_mse(pred, pred, valid, torch.ones(2), name='video')
    model = SimpleNamespace(vae=SimpleNamespace(temporal_downsample_factor=4))
    inputs = {'input_latents': torch.zeros(1, 96, 3, 1, 1), 'image_is_pad': torch.tensor([[False] + [True]*8])}
    with pytest.raises(ValueError): _joint96_temporal_valid_mask(model, inputs)
    model.brainco_allow_empty_future = True
    assert _joint96_temporal_valid_mask(model, inputs).tolist() == [[True, False, False]]
