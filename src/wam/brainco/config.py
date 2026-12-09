"""Human experiment intent -> fully resolved, validated Phoenix training config."""
import copy
import os
from pathlib import Path
import yaml
from .metadata import GROUPS, read_json, write_json, file_hash
from .data import load_package

REPO = Path(__file__).resolve().parents[3]


def read_experiment(path):
    obj = yaml.safe_load(Path(path).read_text())
    if set(obj) != {'schema_version', 'base', 'experiment', 'policy', 'training', 'assets'} or obj['schema_version'] != 1 or obj['base'] != 'phoenix_mwa':
        raise ValueError('Unsupported experiment schema/keys')
    if obj['policy'] != {'groups': list(GROUPS), 'action_horizon': 32}:
        raise ValueError('Select all four joint groups and horizon 32; do not repeat joint/camera names')
    tr = obj['training']
    if set(tr) - {'global_batch_size', 'epochs', 'micro_batch_size', 'seed', 'learning_rate', 'num_workers', 'num_inference_steps', 'training_time_rtc'}:
        raise ValueError('Unknown training keys')
    rtc = tr.get('training_time_rtc', {})
    if not isinstance(rtc, dict) or set(rtc) - {'enabled', 'max_delay_steps'}:
        raise ValueError('Invalid training_time_rtc keys')
    if type(rtc.get('enabled', False)) is not bool:
        raise ValueError('training_time_rtc.enabled must be boolean')
    delay = rtc.get('max_delay_steps', 16)
    if type(delay) is not int or not 0 <= delay < obj['policy']['action_horizon']:
        raise ValueError('training_time_rtc.max_delay_steps must be an integer in [0, action_horizon)')
    for name in ('global_batch_size', 'epochs', 'micro_batch_size'):
        if type(tr.get(name)) is not int or tr[name] <= 0:
            raise ValueError(f'Positive integer {name} required')
    if not 0 < float(tr.get('learning_rate', 5e-5)) <= 1e-2:
        raise ValueError('Invalid learning rate')
    if not 1 <= int(tr.get('num_inference_steps', 10)) <= 1000 or int(tr.get('num_workers', 4)) < 0:
        raise ValueError('Invalid workers/inference steps')
    for key in ('dataset', 'prepared', 'output'):
        if not Path(obj['experiment'][key]).is_absolute():
            raise ValueError(f'experiment.{key} must be absolute')
    for key in ('pretrain', 'common_root', 'csvae', 'dino'):
        if not Path(obj['assets'][key]).is_absolute() or not Path(obj['assets'][key]).exists():
            raise ValueError(f'Missing absolute asset path {key}')
    return obj


def model_config(experiment, registry_path):
    from omegaconf import OmegaConf
    # Resolve upstream's standalone architecture, then bind this dataset's paths.
    source = OmegaConf.load(REPO / 'configs/inference/phoenix_robotwin.yaml')
    source.local_robot_softprompt.registry_path = str(registry_path)
    model = OmegaConf.to_container(source.model, resolve=True)
    model['_target_'] = 'wam.brainco.training.create_model'
    model['joint_visual_codec']['csvae_checkpoint_path'] = experiment['assets']['csvae']
    model['joint_visual_codec']['dino_kwargs']['checkpoint_path'] = experiment['assets']['dino']
    model['mot_checkpoint_mixed_attn'] = True
    model['video_dit_config']['use_gradient_checkpointing'] = True
    model['action_dit_config']['use_gradient_checkpointing'] = True
    model['mot_checkpoint_layer_stride'] = 1
    if 'training_time_rtc' in experiment['training']:
        model['action_dit_config']['training_time_rtc'].update(
            experiment['training']['training_time_rtc'])
    return model


def resolve_training(experiment, world_size):
    from omegaconf import OmegaConf
    from wam.posttrain.guard import validate_scope
    from wam.training.config_validation import validate_training_config
    from wam.training.soft_prompt import validate_soft_prompt_config
    tr, e = experiment['training'], experiment['experiment']
    root = Path(e['prepared'])
    package = load_package(root / 'data')
    if Path(package['dataset_root']).resolve() != Path(e['dataset']).resolve():
        raise ValueError('Experiment/prepared dataset path mismatch')
    micro, batch = tr['micro_batch_size'], tr['global_batch_size']
    if type(world_size) is not int or world_size <= 0 or batch % (micro * world_size):
        raise ValueError('Global batch must be divisible by micro-batch × world size')
    updates = (package['frames'] + batch - 1) // batch
    epoch_padding = updates * batch - package['frames']
    registry = root / 'registry.json'
    model = model_config(experiment, registry)
    cfg = yaml.safe_load((REPO / 'configs/train.yaml').read_text())
    for key in ('defaults', 'hydra'):
        cfg.pop(key, None)
    cfg.update({'output_dir': e['output'], 'batch_size': micro, 'num_workers': tr.get('num_workers', 4),
        'num_epochs': tr['epochs'], 'max_steps': updates * tr['epochs'],
        'gradient_accumulation_steps': batch // (micro * world_size), 'mixed_precision': 'bf16',
        'seed': tr.get('seed', 42), 'learning_rate': tr.get('learning_rate', 5e-5),
        'min_learning_rate': 5e-7, 'weight_decay': 0.01, 'max_grad_norm': 1.0,
        'save_every': updates, 'max_weight_checkpoints': tr['epochs'], 'eval_every': 0,
        'save_training_state': True, 'save_on_train_end': True, 'model': model,
        'init_checkpoint': experiment['assets']['pretrain'], 'resume': None,
        'paths': {'output': e['output'], 'checkpoints': experiment['assets']['common_root']},
        'local_robot_joint96': {'enabled': False},
        'local_robot_softprompt': {'enabled': True, 'registry_path': str(registry), 'init_checkpoint': None},
        'joint96_posttrain': {'enabled': True, 'cached_visuals': False, 'expected_pretrain_step': None,
            'action_video_attention': 'current_and_noisy_future_v1', 'brainco': {'enabled': True}},
        'brainco': {'package_root': str(root / 'data'), 'text_cache': str(root / 'text'),
            'optimizer_group_max_numel': 500_000_000,
            'common_root': experiment['assets']['common_root'], 'experiment_name': e['name'],
            'global_batch_size': batch, 'updates_per_epoch': updates,
            'source_frames': package['frames'], 'epoch_padding_samples': epoch_padding,
            'epoch_padding_policy': 'repeat_first_frames_to_global_batch_no_drops',
            'num_inference_steps': tr.get('num_inference_steps', 10), 'world_size': world_size}})
    reader = {'_target_': 'wam.brainco.data.BrainCoDataset', 'package_root': str(root / 'data'),
        'text_cache': str(root / 'text'), 'registry_path': str(registry), 'domain': 'brainco', 'is_training_set': True, 'epoch_padding_multiple': batch}
    cfg['data'] = {'train': reader, 'val': {**reader, 'is_training_set': False},
        'sampling': {'num_frames': 33, 'action_size': 32, 'action_video_freq_ratio': 4,
                    'memory_video_anchor_size': 0, 'memory_recent_frame_offset': 0}}
    cfg['wandb'] = {'enabled': False, 'mode': 'offline', 'project': 'phoenix-brainco', 'name': e['name']}
    result = OmegaConf.create(cfg)
    validate_scope(result)
    validate_soft_prompt_config(result)
    validate_training_config(result)
    return OmegaConf.to_container(result, resolve=True)


def prepare_text(experiment):
    """Real frozen T5 CPU encoding, no optimizer/model training/GPU use."""
    import torch
    from wam.inference.robocasa_text import RoboCasaInferenceText
    from .metadata import PROMPT, digest
    root = Path(experiment['experiment']['prepared'])
    package = load_package(root / 'data')
    out = root / 'text'
    if (out / 'manifest.json').exists():
        existing = read_json(out / 'manifest.json')
        if existing['sha256'] != digest(existing, ('sha256',)) or existing['package_sha256'] != package['sha256']:
            raise ValueError('Existing text cache identity mismatch')
        for entry in existing['tasks'].values():
            if file_hash(out / entry['file']) != entry['sha256']:
                raise ValueError('Existing text cache changed')
        return existing
    out.mkdir(exist_ok=True)
    os.environ['DIFFSYNTH_MODEL_BASE_PATH'] = experiment['assets']['common_root']
    os.environ['DIFFSYNTH_SKIP_DOWNLOAD'] = '1'
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    cfg = model_config(experiment, root / 'registry.json')
    text = RoboCasaInferenceText(None, cfg, 'cpu')
    manifest = {'schema': 'phoenix.brainco.text.v1', 'package_sha256': package['sha256'],
                'prompt_template': PROMPT, 'encoder': 'UMT5-XXL BF16 CPU; zero-padded features/full attention', 'tasks': {}}
    common = Path(experiment['assets']['common_root'])
    manifest['source_files'] = {str(p.relative_to(common)): file_hash(p)
        for p in common.rglob('*') if p.is_file() and ('t5' in str(p) or 'tokenizer' in str(p))}
    for task, instruction in package['tasks'].items():
        prompt = PROMPT.format(task=instruction)
        context, mask = text.get(prompt)
        path = out / f'task_{task}.pt'
        torch.save({'prompt': prompt, 'context': context, 'mask': mask}, path)
        manifest['tasks'][task] = {'file': path.name, 'sha256': file_hash(path)}
    manifest['sha256'] = digest(manifest)
    write_json(out / 'manifest.json', manifest)
    return manifest
