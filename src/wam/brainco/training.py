"""Opt-in BrainCo training, preserving Phoenix's Joint96 architecture/objective."""
import copy
from pathlib import Path
from .metadata import MAPPING_VERSION


def bounded_optimizer_groups(groups, max_numel):
    """Bound ZeRO flat partitions without changing per-parameter AdamW options."""
    if max_numel <= 0:
        raise ValueError('Positive optimizer group bound required')
    result = []
    for group in groups:
        pending, count = [], 0
        for parameter in group['params']:
            if pending and count + parameter.numel() > max_numel:
                result.append({**group, 'params': pending})
                pending, count = [], 0
            pending.append(parameter)
            count += parameter.numel()
        if pending:
            result.append({**group, 'params': pending})
    return result


def activate_registry(source):
    from wam.embodiment_registry import EmbodimentRegistry
    EmbodimentRegistry.validate(source)
    if source['num_embodiments'] != 28 or source['slot_status'][18] != 'reserved' or source['embodiments'][18] != 'reserved_18':
        raise ValueError('BrainCo requires an unused pretrained embodiment slot 18')
    result = copy.deepcopy(source)
    result['version'] += '.brainco_revotron_revo3.v1'
    result['embodiments'][18] = 'brainco_revotron_revo3'
    result['slot_status'][18] = 'assigned'
    result['assigned_count'] += 1
    result['profile_to_embodiment_id']['brainco_revotron_revo3'] = 18
    EmbodimentRegistry.validate(result)
    return result


def validate_config(cfg):
    from omegaconf import OmegaConf
    get = lambda k, d=None: OmegaConf.select(cfg, k, default=d)
    required = {'joint96_posttrain.enabled': True, 'joint96_posttrain.brainco.enabled': True,
        'joint96_posttrain.cached_visuals': False, 'local_robot_joint96.enabled': False,
        'local_robot_softprompt.enabled': True, 'local_robot_softprompt.init_checkpoint': None,
        'model._target_': 'wam.brainco.training.create_model', 'resume': None,
        'model.action_dit_config.num_embodiments': 28, 'model.action_dit_config.soft_prompt_tokens': 8,
        'model.proprio_dim': 80, 'model.loss.lambda_video': 1.0, 'model.loss.lambda_action': 1.0,
        'model.joint96_three_view': True, 'eval_every': 0}
    for k, v in required.items():
        if get(k) != v:
            raise ValueError(f'BrainCo requires {k}={v!r}')
    for split in ('train', 'val'):
        if get(f'data.{split}._target_') != 'wam.brainco.data.BrainCoDataset' or get(f'data.{split}.domain') != 'brainco':
            raise ValueError('BrainCo requires explicit named data readers')
    if get('data.train.package_root') != get('data.val.package_root'):
        raise ValueError('This comparison uses all training episodes; validation is disabled')


def wrap_datasets(model, train, val, cfg, registry):
    validate_config(cfg)
    if registry.content['embodiments'][18] != 'brainco_revotron_revo3' or train is val or val is None:
        raise ValueError('Invalid BrainCo embodiment/readers')
    for ds in (train, val):
        if ds.embodiment_registry.sha256 != registry.sha256:
            raise ValueError('Dataset/model registry mismatch')
    model.soft_prompt_training_contract = {'domain': 'brainco', 'mapping_version': MAPPING_VERSION,
        'interface': copy.deepcopy(train.interface), 'package_sha256': train.package['sha256'],
        'normalization_sha256': train.package['files']['statistics.json'], 'embodiment_id': 18,
        'all_frame_starts': True, 'tail_video_supervision': 'zero_when_no_real_future'}
    return train, val


def create_model(model_dtype, device, **kwargs):
    # Same upstream checkpoint-only construction used by released inference.
    # Full pretrained policy tensors are restored BEFORE optimizer creation.
    import wam.model.factory as factory
    original = factory.load_wan22_ti2v_5b_components
    def checkpoint_only(**kw):
        kw['skip_dit_load_from_pretrain'] = True
        return original(**kw)
    factory.load_wan22_ti2v_5b_components = checkpoint_only
    try:
        model = factory.create_wam(model_dtype=model_dtype, device=device, **kwargs)
    finally:
        factory.load_wan22_ti2v_5b_components = original
    # Only this data recipe retains final frames with no future video target.
    # Their action supervision remains valid; the missing video loss is zero.
    model.brainco_allow_empty_future = True
    return model


def load_initialization(model, path, *, expected_step=None):
    import torch
    from wam.training.checkpoint import _joint96_identity, joint96_checkpoint_metadata, _load_joint96_checkpoint
    from wam.embodiment_registry import EmbodimentRegistry
    from wam.utils.runtime_contract import semantic_contract
    payload = torch.load(Path(path).resolve(), mmap=True, map_location='cpu', weights_only=True)
    metadata = joint96_checkpoint_metadata(model)
    incoming = copy.deepcopy(_joint96_identity(payload.get('joint96_metadata')))
    prompt = incoming['soft_prompt']
    prompt['registry'] = activate_registry(prompt['registry'])
    prompt['registry_sha256'] = EmbodimentRegistry.content_hash(prompt['registry'])
    if semantic_contract(incoming) != semantic_contract(_joint96_identity(metadata)):
        raise ValueError('BrainCo migration changed an unrelated encoder/model identity')
    key = 'mixtures.action.embodiment_prompt.embedding.weight'
    if bool(torch.count_nonzero(payload['mot'][key][18])):
        raise ValueError('Refusing to repurpose a trained embodiment slot')
    weight = payload['mot'][key].clone()
    weight[18] = model.mot.state_dict()[key][18].to(weight)
    adapted = {**payload, 'mot': {**payload['mot'], key: weight}, 'joint96_metadata': metadata}
    _load_joint96_checkpoint(model, adapted)
    model.model_paths['posttrain_initialization'] = {'path': str(Path(path).resolve()), 'step': payload.get('step')}
    return {'checkpoint': str(Path(path).resolve()), 'pretrain_step': payload.get('step'),
            'new_global_step': 0, 'weights_only': True, 'new_prompt_slot': 18,
            'mapping_version': MAPPING_VERSION, 'unchanged_all_other_tensors': True}


def export_trainer_checkpoint(trainer, weights):
    """One standard export per epoch; distributed errors are broadcast to all ranks."""
    import torch
    from .artifacts import export_checkpoint
    from omegaconf import OmegaConf
    error = None
    if trainer.accelerator.is_main_process:
        try:
            cfg = OmegaConf.to_container(trainer.cfg, resolve=True)
            target = Path(trainer.output_dir) / 'checkpoints' / str(trainer.global_step)
            # train-end can save the same final update again; validate and reuse.
            if target.exists():
                from .artifacts import load_artifacts
                saved, _ = load_artifacts(target)
                if saved['training']['completed_updates'] != trainer.global_step:
                    raise ValueError('Existing export step mismatch')
            else:
                export_checkpoint(weights, cfg, target, completed_updates=trainer.global_step)
        except Exception as exc:
            error = str(exc)
    failed = trainer.accelerator.reduce(torch.tensor(int(error is not None), device=trainer.accelerator.device), reduction='sum')
    if int(failed.item()):
        raise RuntimeError('BrainCo standard export failed: ' + (error or 'see rank 0 log'))
    trainer.accelerator.wait_for_everyone()
