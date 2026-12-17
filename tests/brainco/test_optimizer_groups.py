import torch
from wam.brainco.training import bounded_optimizer_groups


def test_adamw_regrouping_preserves_updates_and_parameter_membership():
    torch.manual_seed(42)
    left = [torch.nn.Parameter(torch.randn(n)) for n in (7, 9, 4, 13, 3)]
    right = [torch.nn.Parameter(p.detach().clone()) for p in left]
    groups = bounded_optimizer_groups([{'params': right, 'lr': 5e-5, 'name': 'wam'}], 16)
    assert [id(p) for g in groups for p in g['params']] == [id(p) for p in right]
    assert all(sum(p.numel() for p in g['params']) <= 16 for g in groups)
    a = torch.optim.AdamW(left, lr=5e-5, betas=(0.9, 0.95), weight_decay=0.01)
    b = torch.optim.AdamW(groups, lr=5e-5, betas=(0.9, 0.95), weight_decay=0.01)
    for _ in range(4):
        for p, q in zip(left, right):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        a.step(); b.step()
        for p, q in zip(left, right):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
