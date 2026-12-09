"""Training-time RTC: condition on the already aligned, committed action prefix."""
import copy
import numpy as np

from wam.brainco.artifacts import load_artifacts
from wam.brainco.data import normalize
from wam.brainco.metadata import project
from .adapter import group_actions
from .runtime import PhoenixPolicy


def inference_settings(value, max_delay, horizon=32):
    value = {} if value is None else value
    if not isinstance(value, dict) or set(value) - {'strategy', 'rtc'}:
        raise ValueError('Unknown inference configuration')
    strategy = value.get('strategy', 'standard')
    if strategy not in ('standard', 'rtc'):
        raise ValueError('Expected standard or rtc strategy')
    result = {'strategy': strategy}
    if strategy == 'standard':
        return result
    rtc = value.get('rtc') or {}
    if not isinstance(rtc, dict) or set(rtc) - {'schedule', 'prefix_horizon', 'max_guidance_weight', 'initial_delay_steps'}:
        raise ValueError('Unknown RTC settings')
    delay = rtc.get('initial_delay_steps', 4)
    if type(delay) is not int or not 0 <= delay <= max_delay:
        raise ValueError(f'RTC initial delay must be an integer in [0,{max_delay}]')
    # revo sends overlap H-s under prefix_horizon; derive execution horizon s.
    overlap = rtc.get('prefix_horizon', horizon - 8)
    if type(overlap) is not int or not 1 <= overlap < horizon:
        raise ValueError('RTC prefix horizon must be in [1, action_horizon)')
    execution = horizon - overlap
    if not delay <= execution <= horizon - delay:
        raise ValueError('RTC requires delay <= execution horizon <= action horizon - delay')
    result.update(initial_delay_steps=delay, execution_horizon=execution,
                  mode='training_time_hard_prefix')
    return result


def aligned_prefix(context, *, max_delay, horizon=32, execution_horizon=8):
    """No second time shift: revo's gateway already aligns to observation time."""
    if context is None:
        return None, 0
    if not isinstance(context, dict):
        raise ValueError('rtc_context must be an object')
    delay = context.get('predicted_delay_steps')
    if type(delay) is not int or not 0 <= delay <= max_delay:
        raise ValueError(f'RTC predicted delay exceeds trained range [0,{max_delay}]')
    if not delay <= execution_horizon <= horizon - delay:
        raise ValueError('RTC delay is incompatible with the execution horizon')
    previous = np.asarray(context.get('prev_chunk_left_over'), dtype=np.float32)
    if previous.ndim != 2 or previous.shape[1] != 56 or not 0 < previous.shape[0] <= horizon:
        raise ValueError('RTC aligned actions must be [N,56], 1 <= N <= 32')
    if len(previous) < delay or not np.isfinite(previous).all():
        raise ValueError('RTC prefix is shorter than the delay or contains nonfinite actions')
    return previous.copy(), delay


class RTCPhoenixPolicy(PhoenixPolicy):
    def __init__(self, checkpoint, **kwargs):
        config, contract = load_artifacts(checkpoint, verify_assets=False)
        if contract['inference_strategies'] != ['standard', 'rtc']:
            raise ValueError('Use the generated RTC deployment export with this backend')
        self.max_delay = config['model']['action_dit_config']['training_time_rtc']['max_delay_steps']
        self.settings = {'strategy': 'standard'}
        self.last_rtc_info = {}
        super().__init__(checkpoint, **kwargs)

    def configure(self, settings):
        self.settings = copy.deepcopy(settings)

    def reset(self):
        super().reset()
        self.last_rtc_info = {}

    def infer(self, observation, rtc_context=None):
        if self.settings['strategy'] == 'standard':
            if rtc_context is not None:
                raise ValueError('RTC context requires rtc strategy')
            return super().infer(observation)
        previous, delay = aligned_prefix(rtc_context, max_delay=self.max_delay,
            execution_horizon=self.settings['execution_horizon'])
        condition = None
        if previous is not None and delay:
            import torch
            from wam.inference.online_action_policy import RTCActionPrefixCondition
            # Only the first delay rows are consumed. Repeat the final known row
            # to obtain the core sampler's fixed horizon without inventing a shift.
            padded = np.concatenate([previous, np.repeat(previous[-1:], 32 - len(previous), axis=0)])
            normalized = project(normalize(padded, self.stats, 'action'), self.interface)
            condition = RTCActionPrefixCondition(
                prev_action_chunk=torch.from_numpy(normalized[None]), inference_delay=delay)
        actions = super().infer(observation, rtc_prefix_condition=condition)
        if delay:
            # BF16 conditioning is rounded internally; preserve exact committed
            # physical actions at the protocol boundary, including normalization.
            full = np.concatenate([actions[g] for g in self.contract['output_joint_groups']], axis=1)
            full[:delay] = previous[:delay]
            actions = group_actions(full, self.contract)
        self.last_rtc_info = {'mode': 'training_time_hard_prefix', 'applied_delay_steps': delay,
                              'bootstrap': previous is None, 'already_aligned_by_host': True}
        return actions
