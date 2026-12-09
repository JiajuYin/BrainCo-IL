"""Observe real optimizer updates and exact epoch coverage on every BrainCo rank."""
import json
import math
import time
from pathlib import Path

import torch


def check_epoch_counts(counts):
    if not bool(torch.all(counts == 1)):
        raise RuntimeError('BrainCo epoch must cover every sampling slot exactly once across all ranks')


class TrainingAudit:
    def __init__(self, trainer):
        self.t = trainer
        self.a = trainer.accelerator
        self.counts = torch.zeros(len(trainer.train_dataset), dtype=torch.int32, device=self.a.device)
        self.micro_steps = 0
        self.loss_sum = torch.zeros((), device=self.a.device)
        self.started = time.monotonic()
        self.last = self.started
        self.path = Path(trainer.output_dir) / f'train_rank{self.a.process_index}.jsonl'
        self.engine_start = int(trainer.model.global_steps)

    def micro(self, sample, loss):
        if self.t.cfg.brainco.get('detect_anomaly', False):
            info = {'micro': self.micro_steps + 1, 'sample_id': torch.as_tensor(sample['sample_id']).reshape(-1).tolist(),
                    'loss': float(loss.detach()), 'local_finite': bool(torch.isfinite(loss.detach()))}
            with self.path.with_name(f'micro_rank{self.a.process_index}.jsonl').open('a') as f:
                f.write(json.dumps(info) + '\n')
        nonfinite = self.a.reduce((~torch.isfinite(loss.detach())).to(torch.int32), reduction='sum')
        if int(nonfinite.item()):
            bad = [name for name, p in self.t.model.named_parameters() if not bool(torch.isfinite(p).all())]
            self.path.with_name(f'nonfinite_rank{self.a.process_index}.json').write_text(json.dumps({
                'micro': self.micro_steps + 1, 'local_loss': float(loss.detach()),
                'sample_id': torch.as_tensor(sample['sample_id']).reshape(-1).tolist(),
                'nonfinite_parameters': bad}, indent=2))
            raise RuntimeError('Non-finite BrainCo loss; refusing optimizer update')
        ids = torch.as_tensor(sample['sample_id'], device=self.a.device, dtype=torch.long).reshape(-1)
        self.counts.index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        self.micro_steps += 1
        self.loss_sum += loss.detach().float()

    def update(self):
        t = self.t
        norm = t.model.get_global_grad_norm() if hasattr(t.model, 'get_global_grad_norm') else None
        if norm is not None and not math.isfinite(float(norm)):
            raise RuntimeError(f'Non-finite BrainCo gradient norm at optimizer update {t.global_step}: {norm}')
        if self.micro_steps != t.global_step * t.gradient_accumulation_steps:
            raise RuntimeError('BrainCo gradient accumulation/update count mismatch')
        if int(t.model.global_steps) - self.engine_start != t.global_step or t.accelerator.optimizer_step_was_skipped:
            raise RuntimeError('DeepSpeed and trainer optimizer update counts disagree')
        loss = self.a.reduce(self.loss_sum / t.gradient_accumulation_steps, reduction='mean')
        self.loss_sum.zero_()
        complete_epoch = t.global_step % int(t.cfg.brainco.updates_per_epoch) == 0
        if complete_epoch:
            check_epoch_counts(self.a.reduce(self.counts, reduction='sum'))
            self.counts.zero_()
        now = time.monotonic()
        record = {'step': t.global_step, 'micro_steps_per_rank': self.micro_steps,
                  'global_batch_size': int(t.cfg.brainco.global_batch_size),
                  'source_frames': int(t.cfg.brainco.get('source_frames', len(t.train_dataset))),
                  'epoch_padding_samples': int(t.cfg.brainco.get('epoch_padding_samples', 0)),
                  'completed_epochs': t.global_step // int(t.cfg.brainco.updates_per_epoch),
                  'epoch_coverage_verified': complete_epoch, 'loss': float(loss.item()),
                  'grad_norm': None if norm is None else float(norm),
                  'update_seconds': now - self.last, 'elapsed_seconds': now - self.started,
                  'lr': float(t.optimizer.param_groups[0]['lr']),
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
        with self.path.open('a') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
        self.last = now
