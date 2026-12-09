import copy
from types import SimpleNamespace

import pytest
import torch
import yaml

from wam.brainco.config import read_experiment, resolve_training
from wam.training.losses import _sample_training_time_rtc_delays


def test_rtc_changes_only_requested_training_objective(prepared, tmp_path):
    _, _, experiment = prepared
    baseline = resolve_training(experiment, 2)
    rtc = copy.deepcopy(experiment)
    rtc['training']['training_time_rtc'] = {'enabled': True, 'max_delay_steps': 16}
    path = tmp_path / 'rtc.yaml'
    path.write_text(yaml.safe_dump(rtc))
    resolved = resolve_training(read_experiment(path), 2)
    assert resolved['model']['action_dit_config']['training_time_rtc'] == rtc['training']['training_time_rtc']
    resolved['model']['action_dit_config']['training_time_rtc']['enabled'] = False
    assert resolved == baseline


@pytest.mark.parametrize('rtc', [True, {'enabled': 'true'}, {'max_delay_steps': 32},
                               {'max_delay_steps': -1}, {'max_delay_steps': True}, {'typo': 16}])
def test_invalid_rtc_rejected(prepared, tmp_path, rtc):
    _, _, experiment = prepared
    experiment['training']['training_time_rtc'] = rtc
    path = tmp_path / 'rtc.yaml'
    path.write_text(yaml.safe_dump(experiment))
    with pytest.raises(ValueError, match='training_time_rtc'):
        read_experiment(path)


def test_rtc_delays_preserve_suffix_targets_at_episode_tail():
    torch.manual_seed(42)
    lengths = torch.tensor([1, 2, 8, 32]).repeat(256)
    padding = torch.arange(32).unsqueeze(0) >= lengths.unsqueeze(1)
    delays = _sample_training_time_rtc_delays(batch_size=len(lengths), action_horizon=32,
        max_delay_steps=16, action_is_pad=padding, device=torch.device('cpu'))
    assert (delays >= 0).all() and (delays <= 16).all()
    assert (delays < lengths).all()
    assert (delays[lengths == 1] == 0).all()
    assert set(delays[lengths == 32].tolist()) == set(range(17))


def joint96_fixture(monkeypatch, enabled, delays):
    """Tiny experts isolate the real joint96 objective; GPU smoke tests real experts."""
    import wam.training.losses as losses
    from wam.model.backbones.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
    inputs = {'input_latents': torch.ones(2, 96, 2, 1, 3),
              'camera_is_pad': torch.zeros(2, 3, dtype=torch.bool),
              'image_is_pad': torch.tensor([[False, False], [False, True]]),
              'action': torch.arange(16, dtype=torch.float32).reshape(2, 4, 2) / 10,
              'action_is_pad': torch.tensor([[False] * 4, [False, True, True, True]]),
              'action_dim_is_pad': torch.tensor([[False, True], [False, True]]),
              'context': torch.zeros(2, 1, 2), 'context_mask': torch.ones(2, 1, dtype=torch.bool)}
    monkeypatch.setattr(losses, 'build_wam_inputs', lambda *a, **kw: inputs)
    monkeypatch.setattr(losses, '_sample_training_time_rtc_delays', lambda **kw: torch.tensor(delays))
    seen = {}
    prediction = torch.ones(2, 4, 2, requires_grad=True)
    def pre(kind, **kw):
        seen[kind] = kw
        tokens = kw['action_tokens'] if kind == 'action' else kw['x'].permute(0, 2, 3, 4, 1).reshape(2, 6, 96)
        return {'tokens': tokens, 'meta': {'grid_size': (2, 1, 3)},
                'freqs': None, 't_mod': None, 'context': kw['context'],
                'context_mask': kw['context_mask'][:, None, :].expand(2, tokens.shape[1], 1)}
    def mot(**kw):
        seen['mot'] = kw
        return kw['embeds_all']
    scheduler = WanContinuousFlowMatchScheduler()
    scheduler.sample_training_t = lambda **kw: torch.full((2,), 500.)
    original_target = scheduler.training_target
    def target(sample, noise, timestep):
        value = original_target(sample, noise, timestep)
        if sample.ndim == 3:
            seen['action_target'] = value
        return value
    scheduler.training_target = target
    model = SimpleNamespace(device='cpu', loss_lambda_video=1., loss_lambda_action=1.,
        brainco_allow_empty_future=True, vae=SimpleNamespace(temporal_downsample_factor=1),
        train_video_scheduler=scheduler, train_action_scheduler=scheduler, mot=mot,
        action_expert=SimpleNamespace(training_time_rtc_enabled=enabled,
            training_time_rtc_max_delay_steps=2, pre_dit=lambda **kw: pre('action', **kw),
            post_dit=lambda *a: prediction),
        video_expert=SimpleNamespace(patch_size=(1, 1, 1), action_conditioned=False,
            pre_dit=lambda **kw: pre('video', **kw), post_dit=lambda *a: torch.zeros(2, 96, 2, 1, 3)))
    torch.manual_seed(42)
    loss, metrics = losses._joint96_training_loss(model, {}, tiled=False)
    return loss, metrics, inputs, prediction, seen, scheduler


def test_joint96_rtc_clean_prefix_visible_and_excluded_from_gradient(monkeypatch):
    loss, metrics, inputs, prediction, seen, scheduler = joint96_fixture(monkeypatch, True, [2, 0])
    assert torch.equal(seen['action']['timestep'], torch.tensor([[0., 0., 500., 500.], [500.] * 4]))
    assert torch.equal(seen['action']['action_tokens'][0, :2, 0], inputs['action'][0, :2, 0])
    assert not seen['action']['action_tokens'][..., 1].any()
    assert seen['mot']['key_masks_all']['action'][0, :2].all()
    assert seen['mot']['query_masks_all']['action'][0, :2].all()
    assert seen['mot']['attention_mask'][6:, 6:8].all()
    valid = torch.tensor([[[False, False], [False, False], [True, False], [True, False]],
                          [[True, False], [False, False], [False, False], [False, False]]])
    error = (prediction - seen['action_target']).square().masked_fill(~valid, 0.)
    expected = (error.flatten(1).sum(1) / valid.flatten(1).sum(1)
                * scheduler.training_weight(torch.tensor([500., 500.]))).mean()
    torch.testing.assert_close(metrics['loss_action'], expected)
    assert metrics['rtc_delay_mean'] == 1.
    loss.backward()
    assert not prediction.grad[~valid].any()
    assert prediction.grad[valid].abs().sum() > 0


def test_joint96_zero_delay_equals_original_objective(monkeypatch):
    baseline = joint96_fixture(monkeypatch, False, [0, 0])
    rtc = joint96_fixture(monkeypatch, True, [0, 0])
    torch.testing.assert_close(baseline[0], rtc[0], rtol=0, atol=0)
    for key, value in baseline[1].items():
        torch.testing.assert_close(value, rtc[1][key], rtol=0, atol=0)
    torch.testing.assert_close(baseline[4]['action']['action_tokens'], rtc[4]['action']['action_tokens'], rtol=0, atol=0)
