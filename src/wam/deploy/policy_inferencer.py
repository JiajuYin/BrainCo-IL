"""Thin framed-stdio v1 server. DESCRIBE imports no torch/model code."""
import argparse
import contextlib
import os
import sys
import time
import traceback
from wam.brainco.artifacts import load_contract
from .protocol import recv_frame, send_frame


def serve(checkpoint, protocol_in, protocol_out, *, policy_factory=None):
    contract = load_contract(checkpoint)
    if 'rtc' in contract['inference_strategies']:
        from .rtc_policy_inferencer import serve as serve_rtc
        return serve_rtc(checkpoint, protocol_in, protocol_out, policy_factory=policy_factory)
    policy = None
    while True:
        message = recv_frame(protocol_in)
        try:
            kind = message.get('type', '').upper()
            if kind == 'DESCRIBE':
                reply = {'type': 'CONTRACT', 'contract': contract,
                         'capabilities': {'inference_strategies': ['standard']}}
            elif kind == 'LOAD':
                inference = message.get('inference_config') or {}
                if inference.get('strategy', 'standard') != 'standard' or set(inference) - {'strategy', 'rtc'}:
                    raise ValueError('This checkpoint supports only its saved standard inference settings')
                if policy is None:
                    if policy_factory is None:
                        from .runtime import PhoenixPolicy
                        factory = PhoenixPolicy
                    else:
                        factory = policy_factory
                    candidate = factory(checkpoint)
                    if message.get('warmup_observation') is not None:
                        candidate.infer(message['warmup_observation'])
                        candidate.reset()
                    policy = candidate
                reply = {'type': 'READY', 'checkpoint_id': contract['checkpoint_id'],
                         'contract_hash': contract['contract_hash'], 'inference_strategy': 'standard'}
            elif kind == 'INFER':
                if policy is None:
                    raise RuntimeError('Send LOAD before INFER')
                if 'request_id' not in message:
                    raise ValueError('INFER requires request_id')
                if message.get('contract_hash', contract['contract_hash']) != contract['contract_hash']:
                    raise ValueError('Request contract hash mismatch')
                started = time.perf_counter()
                actions = policy.infer(message['observation'])
                # Validate even injected runtimes; never send invalid actions.
                import numpy as np
                if set(actions) != set(contract['output_joint_groups']):
                    raise ValueError('Wrong output groups')
                for group, names in contract['output_joint_groups'].items():
                    a = actions[group]
                    if not isinstance(a, np.ndarray) or a.dtype != np.float32 or a.shape != (32, len(names)) or not np.isfinite(a).all():
                        raise ValueError('Invalid action output')
                reply = {'type': 'RESULT', 'request_id': message['request_id'],
                         'contract_hash': contract['contract_hash'], 'actions': actions,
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
    # Catch native library writes as well as Python print().
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    with contextlib.suppress(EOFError, KeyboardInterrupt):
        serve(args.checkpoint, sys.stdin.buffer, protocol_out)


if __name__ == '__main__':
    main()
