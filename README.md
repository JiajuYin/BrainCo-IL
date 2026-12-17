# BrainCo-IL

Deployment compatibility: **revo inference architecture v1.1** (`v1.1` tag).

BrainCo training and inference repository derived from
[OpenPI](https://github.com/Physical-Intelligence/openpi). The maintained
production paths are JAX PI0/PI0.5, ACT, Diffusion Policy, PyTorch Phoenix-MWA
(World-Action Model), LeRobot 2.1 datasets, BrainCo data
transforms, checkpointing, and the Policy Inferencer process used by `revo_deploy`.

## Train

Copy one concise example and edit it:

```bash
cp configs/experiments/pi05.example.yaml my_experiment.yaml
# Select base: pi05, act, diffusion, or phoenix_mwa.
# For diffusion, start with configs/experiments/diffusion.example.yaml.
# For Phoenix-MWA, start with configs/experiments/phoenix_mwa.example.yaml.

uv run python scripts/compute_norm_stats.py --config-path my_experiment.yaml
uv run python scripts/train.py my_experiment.yaml

# For Phoenix-MWA (PyTorch/DeepSpeed, zero-JAX dispatch, RBA-optimized preset):
python scripts/compute_norm_stats.py --config-path my_phoenix.yaml --text --check
python scripts/train.py my_phoenix.yaml --gpus 0,1,2,3 --opt-preset final
```

The human-authored YAML selects dataset, semantic groups, action horizon and
training hyperparameters. It never contains joint names or numeric state/action
slices. Those are resolved from the LeRobot dataset's `meta/info.json`.

Each saved step contains:

```text
params/
assets/
train_config.yaml       # GENERATED / DO NOT EDIT / content + checkpoint ID checked
policy_contract.json    # GENERATED / DO NOT EDIT / contract hash checked
```

`train_config.yaml` rebuilds the exact preprocessing, normalization, model and
unnormalization pipeline. `policy_contract.json` describes named inputs and
grouped absolute action outputs for deployment. Regenerate these artifacts;
manual edits are rejected. Both generated files carry the same checkpoint ID,
so mixing artifacts from different training steps fails before model loading.

## Policy Inferencer

The only production deployment entry point is an independent process:

```bash
uv run python -m openpi.deploy.policy_inferencer --checkpoint /path/to/checkpoint
```

It implements framed protocol v1:

```text
DESCRIBE -> CONTRACT
LOAD -> READY
INFER -> RESULT
RESET / CLOSE / ERROR
```

The inferencer has no ROS dependency. It accepts named joint groups and raw RGB
images, orders/selects features using checkpoint metadata, runs the full model
pipeline, and returns named grouped `float32[T, D]` absolute actions. PI0.5, ACT,
Diffusion Policy, and Phoenix-MWA use the same boundary; `revo_deploy` does not know the
model type. Runtime capabilities come from `DESCRIBE`: PI0/PI0.5 and RTC-enabled
Phoenix-MWA advertise `standard` and `rtc`, while ACT and Diffusion Policy advertise
`standard`.

## Diffusion Policy

See [the integration guide](docs/diffusion_policy.md) for architecture, training,
export and `revo_deploy` registration/validation commands. This is a JAX adaptation
of the official CNN + conditional U-Net policy: epsilon MSE, cosine DDPM or DDIM,
and EMA deployment weights. It uses **one observation frame from three cameras**,
BrainCo quantile normalization and internal arm deltas, and returns absolute joint
positions. Multi-frame history, language conditioning, RTC, and importing upstream
PyTorch checkpoints are not supported. Training and inference use float32.

The trainer finalizes saved steps through `openpi.deploy.export_checkpoint`,
which re-reads generated configs and validates IDs, hashes and normalization assets.
To regenerate the standard artifacts for an existing saved step:

```bash
uv run python -m openpi.deploy.export_checkpoint --checkpoint /absolute/checkpoint/step
```

## Phoenix-MWA (World-Action Model)

See [the Phoenix-MWA guide](docs/phoenix_mwa.md) for architecture, data preparation,
multi-GPU DeepSpeed training, checkpoint export, and `revo_deploy` protocol v1 serving,
and [the RBA optimization report](docs/phoenix_mwa_optimization.md) for verified kernel
and training infrastructure benchmarks (official bracketed `ref0 -> cand -> ref1`: **`1.91x` E2E / `2.70x` GPU micro-step speedup**,
`max_z = 0.045 <= 3.0`, switches-OFF `PASS_N0`, strict BF16 + FP32 master precision, all optimizations opt-in via
`--opt-preset final` or `PHOENIX_OPT_*` env vars).

## Core layout

```text
configs/experiments/                  concise pi05/act/diffusion/phoenix_mwa examples
scripts/train.py                      training loop and generated artifacts
src/openpi/models/                    PI0/PI0.5, ACT and Diffusion Policy
src/wam/                              Phoenix-MWA (Joint96 MoT + RBA optimizations)
src/openpi/training/                  config, data, optimizer, checkpoint IO
src/openpi/policies/brainco_policy.py BrainCo transforms and feature selection
src/openpi/deploy/contract.py         generated PolicyContract
src/openpi/deploy/policy_inferencer.py subprocess inference boundary
src/openpi/deploy/protocol.py         framed ndarray transport
```

## License

Apache-2.0, inherited from upstream OpenPI. Adapted Diffusion Policy and integrated Phoenix-MWA portions retain
their upstream notices and licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `LICENSES/`.
