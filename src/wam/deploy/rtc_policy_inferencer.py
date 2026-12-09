"""Separate framed-stdio backend for training-time RTC Joint96 checkpoints."""
import argparse
import contextlib
import os
import sys
import time
import traceback
import numpy as np

from wam.brainco.artifacts import load_artifacts
from .protocol import recv_frame, send_frame
from .rtc_runtime import inference_settings


def serve(checkpoint, protocol_in, protocol_out, *, policy_factory=None):
    config, contract = load_artifacts(checkpoint, verify_assets=False)
    if contract['inference_strategies'] != ['standard', 'rtc']:
        raise ValueError('Select the generated RTC deployment export (3930_rtc)')
    max_delay = config['model']['action_dit_config']['training_time_rtc']['max_delay_steps']
    policy = None
    loaded_settings = None
    while True:
        message = recv_frame(protocol_in)
        try:
            kind = message.get('type', '').upper()
            if kind == 'DESCRIBE':
                reply = {'type': 'CONTRACT', 'contract': contract,
                    'capabilities': {'inference_strategies': ['standard', 'rtc'],
                        'rtc_modes': ['training_time_hard_prefix'], 'rtc_max_delay_steps': max_delay,
                        'rtc_context_alignment': 'host_aligned_absolute_joint_positions',
                        'rtc_unused_guidance_settings': ['schedule', 'max_guidance_weight']}}
            elif kind == 'LOAD':
                settings = inference_settings(message.get('inference_config'), max_delay)
                if policy is not None and settings != loaded_settings:
                    raise ValueError('Start a new inferencer to change inference strategy/settings')
                if policy is None:
                    if policy_factory is None:
                        from .rtc_runtime import RTCPhoenixPolicy
                        factory = RTCPhoenixPolicy
                    else:
                        factory = policy_factory
                    candidate = factory(checkpoint)
                    candidate.configure(settings)
                    if message.get('warmup_observation') is not None:
                        candidate.infer(message['warmup_observation'])
                        candidate.reset()
                    policy, loaded_settings = candidate, settings
                reply = {'type': 'READY', 'checkpoint_id': contract['checkpoint_id'],
                    'contract_hash': contract['contract_hash'], 'inference_strategy': settings['strategy'],
                    'effective_inference_settings': settings}
            elif kind == 'INFER':
                if policy is None:
                    raise RuntimeError('Send LOAD before INFER')
                if type(message.get('request_id')) is not int:
                    raise ValueError('INFER requires an integer request_id')
                if message.get('contract_hash', contract['contract_hash']) != contract['contract_hash']:
                    raise ValueError('Request contract hash mismatch')
                started = time.perf_counter()
                actions = policy.infer(message['observation'], message.get('rtc_context'))
                if set(actions) != set(contract['output_joint_groups']):
                    raise ValueError('Wrong output groups')
                for group, names in contract['output_joint_groups'].items():
                    a = actions[group]
                    if not isinstance(a, np.ndarray) or a.dtype != np.float32 or a.shape != (32, len(names)) or not np.isfinite(a).all():
                        raise ValueError('Invalid action output')
                reply = {'type': 'RESULT', 'request_id': message['request_id'],
                    'contract_hash': contract['contract_hash'], 'actions': actions,
                    'rtc': getattr(policy, 'last_rtc_info', {}),
                    'timing': {'inferencer_total_ms': (time.perf_counter() - started) * 1000}}
            elif kind == 'RESET':
                if policy is not None:
                    policy.reset()
                reply = {'type': 'RESET_DONE'}
            elif kind == 'CLOSE':
                send_frame(protocol_out, {'type': 'CLOSED'})
                return
            else:
                raise ValueError(f'Unknown protocol message {kind!r}')
            send_frame(protocol_out, reply)
        except Exception as exc:
            send_frame(protocol_out, {'type': 'ERROR', 'request_id': message.get('request_id'),
                'error': str(exc), 'traceback': traceback.format_exc()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    with contextlib.suppress(EOFError, KeyboardInterrupt):
        serve(args.checkpoint, sys.stdin.buffer, protocol_out)


if __name__ == '__main__':
    main()
