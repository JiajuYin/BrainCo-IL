"""CPU preparation and explicit, separately invoked training entrypoints."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import yaml
from .config import REPO, read_experiment, resolve_training, prepare_text
from .data import prepare_dataset, load_package, verify_sources
from .metadata import read_json, write_json


def check_data(experiment):
    import torch
    from .data import BrainCoDataset
    root = Path(experiment['experiment']['prepared'])
    source_count = verify_sources(root / 'data')
    ds = BrainCoDataset(root / 'data', root / 'text', root / 'registry.json')
    checks = []
    # Real first/last windows of EVERY episode detect decoder alignment and cross-episode mistakes.
    for ep in ds.package['episodes']:
        for index in (ep['start'], ep['start'] + ep['length'] - 1):
            sample = ds[index]
            assert sample['sample_id'] == index
            assert sample['video'].shape == (3, 3, 9, 256, 256)
            assert sample['action'].shape == (32, 80) and sample['action_dim_is_pad'].sum() == 24
            assert sample['proprio'].shape == (1, 80)
            for key in ('video', 'action', 'proprio', 'context'):
                assert torch.isfinite(sample[key]).all(), key
            if index == ep['start'] + ep['length'] - 1:
                assert sample['action_is_pad'].sum() == 31
                assert sample['image_is_pad'].sum() == 8
                assert sample['action_mask'].sum() == 56
            checks.append({'episode': ep['episode_index'], 'sample_id': index,
                           'valid_action_steps': int((~sample['action_is_pad']).sum())})
    report = {'ok': True, 'frames': len(ds), 'episodes': len(ds.package['episodes']), 'source_files_verified': source_count,
              'real_windows_checked': len(checks), 'checks': checks, 'gpu_used': False,
              'model_forward_backward_tested': False}
    write_json(root / 'data_validation.json', report)
    return report


def launch(experiment, gpu_ids, smoke_updates=None, detect_anomaly=False, opt_preset=None):
    ids = gpu_ids.split(',')
    if not all(x.isdigit() for x in ids) or len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError('Specify at least two distinct physical GPU IDs; no automatic allocation')
    cfg = resolve_training(experiment, len(ids))
    if detect_anomaly:
        if smoke_updates is None:
            raise ValueError('Autograd anomaly detection is restricted to isolated smoke runs')
        cfg['brainco']['detect_anomaly'] = True
    if smoke_updates is not None:
        if not 1 <= smoke_updates < cfg['max_steps']:
            raise ValueError('Smoke updates must be positive and smaller than the formal run')
        cfg['output_dir'] += f'_smoke{smoke_updates}'
        cfg['brainco']['experiment_name'] += f'_smoke{smoke_updates}'
        cfg['brainco']['stop_after_step'] = smoke_updates
        cfg['save_every'] = smoke_updates
        cfg['save_on_train_end'] = False
        cfg['log_every'] = 1
    root = Path(experiment['experiment']['prepared'])
    if not read_json(root / 'data_validation.json')['ok']:
        raise ValueError('Complete real-data CPU validation before training')
    verify_sources(root / 'data')
    query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used', '--format=csv,noheader,nounits'], text=True)
    rows = {s[0].strip(): (s[1].strip(), int(s[2]), int(s[3])) for l in query.splitlines() if (s := l.split(','))}
    active = set(subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True).splitlines())
    for i in ids:
        if i not in rows or rows[i][1] < 80000 or rows[i][2] > 1024 or rows[i][0] in active:
            raise ValueError(f'GPU {i} is missing, smaller than 80GB, or occupied; refusing launch')
    output = Path(cfg['output_dir'])
    output.mkdir(parents=True, exist_ok=False)
    resolved = output / 'resolved.yaml'
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False))
    from wam.optimizations import ds_overlap_enabled as _phoenix_ds_overlap
    ds = read_json(REPO / 'scripts/ds_configs/ds_joint96_posttrain_zero1.json')
    ds.update(train_batch_size=cfg['brainco']['global_batch_size'],
              train_micro_batch_size_per_gpu=cfg['batch_size'], gradient_accumulation_steps=cfg['gradient_accumulation_steps'])
    use_ds_overlap = _phoenix_ds_overlap() or (
        bool(opt_preset) and str(opt_preset).lower() == 'final'
        and os.environ.get('PHOENIX_OPT_DS_OVERLAP', '').lower() not in {'0', 'false', 'off', 'no'}
    )
    if use_ds_overlap:
        zero_cfg = ds.setdefault('zero_optimization', {})
        zero_cfg['overlap_comm'] = True
        zero_cfg['contiguous_gradients'] = True
    write_json(output / 'deepspeed.json', ds)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(ids),
           'DIFFSYNTH_MODEL_BASE_PATH': experiment['assets']['common_root'], 'DIFFSYNTH_SKIP_DOWNLOAD': '1'}
    if opt_preset:
        env['PHOENIX_OPT_PRESET'] = str(opt_preset)
    env.pop('PYTHONPATH', None)
    cmd = [sys.executable, '-m', 'accelerate.commands.launch', '--use_deepspeed',
           '--num_processes', str(len(ids)), '--num_machines', '1', '--machine_rank', '0',
           '--mixed_precision', 'bf16', '--main_process_port', str(port),
           '--deepspeed_config_file', str(output / 'deepspeed.json'), '-m',
           'wam.brainco.cli', 'run-config', str(resolved)]
    write_json(output / 'launch.json', {'command': cmd, 'physical_gpu_ids': ids})
    return subprocess.call(cmd, env=env, cwd='/tmp')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'check', 'plan', 'train'):
        s = sub.add_parser(name); s.add_argument('experiment')
        if name == 'prepare': s.add_argument('--text', action='store_true')
        if name == 'plan': s.add_argument('--world-size', type=int, default=4); s.add_argument('--output')
        if name == 'train':
            s.add_argument('--gpus', required=True)
            s.add_argument('--smoke-updates', type=int, help='Separate short run; keeps formal LR schedule and batch geometry')
            s.add_argument('--detect-anomaly', action='store_true')
            s.add_argument('--opt-preset', choices=['off', 'final'], default=None, help='Optional RBA-verified optimization preset (default: off)')
    s = sub.add_parser('run-config'); s.add_argument('resolved')
    args = p.parse_args()
    if args.command == 'run-config':
        # Internal distributed worker: cannot be mistaken for CPU preparation.
        if int(os.environ.get('WORLD_SIZE', '0')) < 2:
            raise RuntimeError('Run through the explicit multi-GPU train command')
        from omegaconf import OmegaConf
        from wam.runtime import run_training
        from wam.posttrain.guard import validate_scope, install_import_guard
        cfg = OmegaConf.load(args.resolved)
        if cfg.brainco.get('detect_anomaly', False):
            import torch
            torch.autograd.set_detect_anomaly(True)
        if int(os.environ['WORLD_SIZE']) != cfg.brainco.world_size:
            raise ValueError('World size differs from resolved training recipe')
        os.environ['DIFFSYNTH_MODEL_BASE_PATH'] = cfg.brainco.common_root
        os.environ['DIFFSYNTH_SKIP_DOWNLOAD'] = '1'
        install_import_guard(); validate_scope(cfg); run_training(cfg)
        return
    e = read_experiment(args.experiment)
    if args.command == 'prepare':
        from .training import activate_registry
        root = Path(e['experiment']['prepared']); root.mkdir(parents=True, exist_ok=True)
        if (root / 'data').exists():
            package = load_package(root / 'data')
            if Path(package['dataset_root']).resolve() != Path(e['experiment']['dataset']).resolve():
                raise ValueError('Prepared data belongs to another dataset')
        else:
            package = prepare_dataset(e['experiment']['dataset'], root / 'data')
        registry = activate_registry(read_json(REPO / 'configs/embodiment_registry/local_robot37_arm18_capacity28_v1.json'))
        if (root / 'registry.json').exists() and read_json(root / 'registry.json') != registry:
            raise ValueError('Existing registry differs; use a new preparation directory')
        write_json(root / 'registry.json', registry)
        print(json.dumps({'prepared_frames': package['frames'], 'training_started': False}), flush=True)
        if args.text: prepare_text(e)
    elif args.command == 'check':
        result = check_data(e)
        print(json.dumps({k: v for k, v in result.items() if k != 'checks'}))
    elif args.command == 'plan':
        cfg = resolve_training(e, args.world_size)
        text = yaml.safe_dump(cfg, sort_keys=False)
        if args.output: Path(args.output).write_text(text)
        else: print(text)
    elif args.command == 'train':
        raise SystemExit(launch(e, args.gpus, args.smoke_updates, args.detect_anomaly, opt_preset=args.opt_preset))


if __name__ == '__main__':
    main()
