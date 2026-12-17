import torch
from wam.brainco.artifacts import export_checkpoint, load_artifacts
from wam.brainco.config import resolve_training


def test_training_export_advertises_rtc_without_manual_envelope(prepared, tmp_path):
    root, package, experiment = prepared
    experiment['training']['training_time_rtc'] = {'enabled': True, 'max_delay_steps': 16}
    cfg = resolve_training(experiment, 4)
    weight = tmp_path / 'rtc_weights.pt'
    torch.save({'step': 5, 'mot': {'synthetic': torch.zeros(2)},
        'joint96_metadata': {'soft_prompt': {'training_contract': {
            'package_sha256': package['sha256'], 'interface': package['interface']}}}}, weight)
    dest = export_checkpoint(weight, cfg, tmp_path / 'export_rtc', completed_updates=5)
    saved, contract = load_artifacts(dest)
    assert contract['inference_strategies'] == ['standard', 'rtc']
    assert saved['model']['action_dit_config']['training_time_rtc']['enabled'] is True
