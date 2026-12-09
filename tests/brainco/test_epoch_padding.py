import torch
from wam.brainco.data import BrainCoDataset
from wam.brainco.config import resolve_training


def test_epoch_padding_keeps_all_frames_and_reports_repeats(prepared):
    root, package, experiment = prepared
    ds = BrainCoDataset(root/'data', root/'text', root/'registry.json', epoch_padding_multiple=10)
    assert len(ds) == 20 and package['frames'] == 16
    assert set(i % package['frames'] for i in range(len(ds))) == set(range(16))
    original, padded = ds[0], ds[16]
    assert padded['sample_id'] == 16 and padded['source_sample_id'] == 0
    for key in ('action', 'video', 'proprio'):
        torch.testing.assert_close(original[key], padded[key], rtol=0, atol=0)
    experiment['training']['global_batch_size'] = 10
    cfg = resolve_training(experiment, 2)
    assert cfg['brainco']['epoch_padding_samples'] == 4
    assert cfg['brainco']['source_frames'] == 16
    assert cfg['brainco']['updates_per_epoch'] == 2
    assert cfg['max_steps'] == 10
