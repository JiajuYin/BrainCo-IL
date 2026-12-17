import json
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from wam.brainco.audit import TrainingAudit, check_epoch_counts


@pytest.mark.parametrize('counts', [[0, 1], [2, 1], [2, 0]])
def test_epoch_rejects_missing_or_repeated_samples(counts):
    with pytest.raises(RuntimeError, match='exactly once'):
        check_epoch_counts(torch.tensor(counts))


def test_update_accumulation_and_complete_coverage(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 1024)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda: 2048)
    a = SimpleNamespace(device='cpu', process_index=0, optimizer_step_was_skipped=False,
                        reduce=lambda value, reduction: value)
    t = SimpleNamespace(accelerator=a, train_dataset=range(16), model=SimpleNamespace(global_steps=0),
                        global_step=0, gradient_accumulation_steps=8, output_dir=str(tmp_path),
                        optimizer=SimpleNamespace(param_groups=[{'lr': 5e-5}]),
                        cfg=OmegaConf.create({'brainco': {'global_batch_size': 16, 'updates_per_epoch': 1}}))
    audit = TrainingAudit(t)
    for i in range(8):
        audit.micro({'sample_id': [2*i, 2*i+1]}, torch.tensor(float(i)))
    t.global_step = t.model.global_steps = 1
    audit.update()
    row = json.loads(audit.path.read_text())
    assert row['loss'] == 3.5 and row['epoch_coverage_verified'] and row['completed_epochs'] == 1
    assert not torch.any(audit.counts)
    t.global_step = 2
    with pytest.raises(RuntimeError, match='accumulation'):
        audit.update()


def test_nonfinite_loss_rejected_before_backward(tmp_path):
    a = SimpleNamespace(device='cpu', process_index=0, reduce=lambda value, reduction: value)
    t = SimpleNamespace(accelerator=a, train_dataset=range(16), model=SimpleNamespace(global_steps=0),
                        output_dir=str(tmp_path), cfg=OmegaConf.create({'brainco': {}}))
    t.model.named_parameters = lambda: iter(())
    audit = TrainingAudit(t)
    with pytest.raises(RuntimeError, match='Non-finite'):
        audit.micro({'sample_id': [0]}, torch.tensor(float('nan')))
