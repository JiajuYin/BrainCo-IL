import io
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import yaml

from wam.brainco.artifacts import load_artifacts
from wam.brainco.metadata import digest
from wam.brainco.rtc_artifacts import export_rtc_deployment
from wam.deploy.protocol import recv_frame, send_frame
from wam.deploy.rtc_runtime import aligned_prefix, inference_settings


@pytest.fixture
def rtc_exported(exported, tmp_path):
    source, _ = exported
    path = source/'train_config.yaml'
    cfg = yaml.safe_load(path.read_text())
    cfg['model']['action_dit_config']['training_time_rtc'] = {'enabled': True, 'max_delay_steps': 16}
    cfg['content_sha256'] = digest(cfg, ('content_sha256',))
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    before = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    target = export_rtc_deployment(source, tmp_path/'rtc')
    assert before == {str(p.relative_to(source)): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    result, contract = load_artifacts(target)
    assert contract['inference_strategies'] == ['standard', 'rtc']
    assert result['assets'] == cfg['assets']
    return target


def test_non_rtc_checkpoint_cannot_advertise_rtc(exported, tmp_path):
    with pytest.raises(ValueError, match='trained with RTC'):
        export_rtc_deployment(exported[0], tmp_path/'rtc')


@pytest.mark.parametrize('delay', [-1, 17, True, 2.5])
def test_invalid_delay_fails_before_inference(delay):
    with pytest.raises(ValueError):
        aligned_prefix({'predicted_delay_steps': delay, 'prev_chunk_left_over': np.zeros((32, 56))},
                       max_delay=16, execution_horizon=16)


def test_host_prefix_is_not_shifted_again():
    original = np.arange(12*56, dtype=np.float32).reshape(12, 56)
    result, delay = aligned_prefix({'predicted_delay_steps': 4, 'prev_chunk_left_over': original,
                                   'snapshot_advance_steps': 3}, max_delay=16)
    np.testing.assert_array_equal(result, original)
    assert delay == 4 and result is not original
    with pytest.raises(ValueError, match='shorter'):
        aligned_prefix({'predicted_delay_steps': 4, 'prev_chunk_left_over': original[:3]}, max_delay=16)
    with pytest.raises(ValueError, match='execution horizon'):
        aligned_prefix({'predicted_delay_steps': 9, 'prev_chunk_left_over': original}, max_delay=16)


def test_gateway_overlap_is_converted_to_execution_horizon():
    settings = inference_settings({'strategy': 'rtc', 'rtc': {
        'prefix_horizon': 24, 'initial_delay_steps': 4, 'schedule': 'exp',
        'max_guidance_weight': 5.}}, 16)
    assert settings['execution_horizon'] == 8
    with pytest.raises(ValueError, match='requires delay'):
        inference_settings({'strategy': 'rtc', 'rtc': {'prefix_horizon': 24, 'initial_delay_steps': 9}}, 16)


@pytest.mark.parametrize('entry', ['policy_inferencer', 'rtc_policy_inferencer'])
def test_rtc_protocol_context_reset_and_configuration(rtc_exported, entry):
    import importlib
    serve = importlib.import_module('wam.deploy.' + entry).serve
    _, contract = load_artifacts(rtc_exported)
    events = []
    class Fake:
        def configure(self, settings): events.append(settings)
        def reset(self): events.append('reset')
        def infer(self, observation, rtc_context=None):
            events.append(rtc_context)
            return {g: np.zeros((32, len(ns)), np.float32) for g, ns in contract['output_joint_groups'].items()}
    inp, out = io.BytesIO(), io.BytesIO()
    context = {'predicted_delay_steps': 4, 'prev_chunk_left_over': np.zeros((32, 56), np.float32)}
    for msg in [{'type': 'DESCRIBE'}, {'type': 'LOAD', 'inference_config': {'strategy': 'rtc'}},
                {'type': 'INFER', 'request_id': 1, 'observation': {}, 'rtc_context': context},
                {'type': 'LOAD', 'inference_config': {'strategy': 'standard'}},
                {'type': 'RESET'}, {'type': 'CLOSE'}]:
        send_frame(inp, msg)
    inp.seek(0); serve(rtc_exported, inp, out, policy_factory=lambda _: Fake()); out.seek(0)
    replies = [recv_frame(out) for _ in range(6)]
    assert [r['type'] for r in replies] == ['CONTRACT', 'READY', 'RESULT', 'ERROR', 'RESET_DONE', 'CLOSED']
    assert replies[0]['capabilities']['rtc_modes'] == ['training_time_hard_prefix']
    assert events[0] == inference_settings({'strategy': 'rtc'}, 16)
    assert events[1]['predicted_delay_steps'] == 4 and events[-1] == 'reset'


def fake_joint_sampler(monkeypatch, delay=None):
    from wam.inference import frame_joint
    from wam.inference.online_action_policy import RTCActionPrefixCondition
    from wam.model.backbones.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
    recorded = []
    def pre(kind, **kw):
        if kind == 'action':
            recorded.append((kw['action_tokens'].clone(), kw['timestep'].clone()))
            tokens = kw['action_tokens']
        else:
            tokens = kw['x'].permute(0, 2, 3, 4, 1).reshape(1, 9, 96)
        return {'tokens': tokens, 'context': kw['context'],
            'context_mask': torch.ones((1, tokens.shape[1], 1), dtype=torch.bool),
            'freqs': None, 't_mod': None, 'meta': {'tokens_per_frame': 3}}
    scheduler = WanContinuousFlowMatchScheduler()
    model = SimpleNamespace(eval=lambda: None, device='cpu', torch_dtype=torch.float32,
        joint96_three_view=True, proprio_dim=80, proprio_encoder=None,
        understanding_enabled=False, future_delta_enabled=False,
        _action_token_seq_len_for_mask=lambda h: h, vae=SimpleNamespace(temporal_downsample_factor=4),
        infer_video_scheduler=scheduler, infer_action_scheduler=scheduler,
        mot=lambda **kw: kw['embeds_all'],
        action_expert=SimpleNamespace(action_dim=80, training_time_rtc_enabled=True,
            training_time_rtc_max_delay_steps=16, pre_dit=lambda **kw: pre('action', **kw),
            post_dit=lambda tokens, _: torch.ones_like(tokens)),
        video_expert=SimpleNamespace(action_conditioned=False, patch_size=(1, 1, 1),
            pre_dit=lambda **kw: pre('video', **kw), post_dit=lambda *a: torch.zeros(1, 96, 3, 1, 3)))
    monkeypatch.setattr(frame_joint.video_codec, 'encode_input_image_latents_tensor',
                        lambda *a, **kw: torch.zeros(1, 96, 1, 1, 3))
    dim_pad = torch.arange(80)[None] >= 56
    previous = torch.arange(32*80, dtype=torch.float32).reshape(1, 32, 80)/100
    prefix = None if delay is None else RTCActionPrefixCondition(previous, delay)
    result = frame_joint.infer_frame_joint_window(model, None, torch.zeros(1, 3, 3, 256, 256), 9, 32,
        proprio=torch.zeros(1, 80), context=torch.zeros(1, 1, 2), context_mask=torch.ones(1, 1, dtype=torch.bool),
        camera_is_pad=torch.zeros(1, 3, dtype=torch.bool), action_dim_is_pad=dim_pad,
        proprio_dim_is_pad=dim_pad, num_inference_steps=3, seed=42, decode_video=False,
        rtc_prefix_condition=prefix)
    return result, recorded, previous.masked_fill(dim_pad[:, None], 0)


def test_joint_sampler_clamps_prefix_at_every_denoising_step(monkeypatch):
    result, recorded, previous = fake_joint_sampler(monkeypatch, 4)
    assert len(recorded) == 3
    for action, time in recorded:
        torch.testing.assert_close(action[:, :4], previous[:, :4], rtol=0, atol=0)
        assert time.shape == (1, 32) and not time[:, :4].any() and (time[:, 4:] > 0).all()
        assert not action[..., 56:].any()
    torch.testing.assert_close(result['action'][:4], previous[0, :4], rtol=0, atol=0)
    assert not result['action'][..., 56:].any()


def test_joint_sampler_zero_delay_matches_standard(monkeypatch):
    standard = fake_joint_sampler(monkeypatch)[0]['action']
    rtc = fake_joint_sampler(monkeypatch, 0)[0]['action']
    torch.testing.assert_close(rtc, standard, rtol=0, atol=0)
    with pytest.raises(ValueError, match='trained maximum'):
        fake_joint_sampler(monkeypatch, 17)
