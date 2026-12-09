# Phoenix-MWA in BrainCo-IL

`Phoenix-MWA` is integrated into `BrainCo-IL` as a first-class World-Action Model (VLA) alongside `PI0/PI0.5`, `ACT`, and `Diffusion Policy`. It shares the same human-authored experiment YAML schema (`schema_version: 1`, `base: phoenix_mwa`), the same `scripts/compute_norm_stats.py` and `scripts/train.py` entry points, and the same `revo_deploy` framed-stdio protocol v1 (`openpi.deploy.policy_inferencer`).

## Architecture Overview

- **Backbone**: Joint96 3-view Mixture-of-Transformers (`MoT`) coupling a 30-layer `VideoDiT` (`hidden_dim=3072`, `ffn_dim=14336`) and a 30-layer `ActionDiT` (`hidden_dim=1024`, `ffn_dim=4096`) — **6.02B trainable parameters** initialized from `pretrain_256013.pt`.
- **Visual Codecs (frozen)**: `Wan2.2_VAE` (48-ch video latent) + `DINOv3` + `CSVAE` (48-ch semantic/structural latent) = 96-ch Joint96 video representation across 3 cameras (`cam_head`, `cam_left_wrist`, `cam_right_wrist`, `T=9`, `256x256`).
- **Action / State Interface**: BrainCo Revotron/Revo3 named **56D** joint interface (`left_arm` 7 + `right_arm` 7 + `left_hand` 21 + `right_hand` 21) mapped deterministically into canonical 80D slots (`action_horizon=32`) with embodiment soft prompt and **Training-Time Real-Time Chunking (RTC)** (`max_delay_steps=16`).
- **Runtime Stack**: PyTorch `2.7.1` + DeepSpeed ZeRO-1 BF16 (`--opt-preset final` adds RBA-verified infra optimizations; all switches are OFF by default).

## Environment Setup

`PI0.5` / `ACT` / `Diffusion Policy` use the JAX environment managed by `uv`. `Phoenix-MWA` uses PyTorch `2.7.1` + DeepSpeed (`pyproject.toml` `[project.optional-dependencies] phoenix`) and can be run from a dedicated PyTorch environment without installing JAX:

```bash
pip install -e ".[phoenix]" --no-deps  # or install into your PyTorch 2.7.1 + CUDA 12.8 conda/venv
```

## 1. Author Experiment YAML

Copy and edit the example experiment file (no joint indices or camera slices — resolved automatically from LeRobot v2.1 `meta/info.json`):

```bash
cp configs/experiments/phoenix_mwa.example.yaml my_phoenix.yaml
```

Key fields:
- `schema_version: 1` and `base: phoenix_mwa`
- `experiment.{name, dataset, prepared, output}` (absolute paths)
- `policy.{groups, action_horizon}` (all 4 Revotron/Revo3 groups, `action_horizon: 32`)
- `training.{global_batch_size, micro_batch_size, epochs, learning_rate, training_time_rtc}`
- `assets.{pretrain, common_root, csvae, dino}` (paths to `pretrain_256013.pt`, Wan2.2 VAE/T5 root, `csvae.pt`, `dino110k.pt`)

## 2. Prepare Dataset, Norm Stats & Frozen Text Cache (CPU)

Using the unified `BrainCo-IL` entry point (automatically dispatches to `wam.brainco.cli prepare` without importing JAX):

```bash
python scripts/compute_norm_stats.py --config-path my_phoenix.yaml --text --check
```

Or invoke the Phoenix CLI directly:

```bash
python -m wam.brainco.cli prepare my_phoenix.yaml --text
python -m wam.brainco.cli check my_phoenix.yaml
```

This builds `statistics.json`, `registry.json`, frozen UMT5-XXL CPU text embeddings (`text/manifest.json`), and validates real first/last windows of every episode (`data_validation.json`).

## 3. Train (Multi-GPU DeepSpeed ZeRO-1)

Launch with the RBA-verified `--opt-preset final` (recommended for 80GB GPUs — **`2.82x` faster GPU micro-steps**, `max_z = 0.039 <= 3.0`, peak VRAM ~31 GiB at `micro_batch_size=1`):

```bash
python scripts/train.py my_phoenix.yaml --gpus 0,1,2,3 --opt-preset final
```

To run with exact upstream reference behavior (all optimization switches OFF, `N0` bitwise parity):

```bash
python scripts/train.py my_phoenix.yaml --gpus 0,1,2,3 --opt-preset off
```

Short isolated smoke run:

```bash
python scripts/train.py my_phoenix.yaml --gpus 0,1 --smoke-updates 10 --opt-preset final
```

See [docs/phoenix_mwa_optimization.md](phoenix_mwa_optimization.md) for the full optimization switch table, profiling breakdown, and statistical verification results.

## 4. Export & Serve (`revo_deploy` Protocol v1)

Export a trained checkpoint directory into a self-contained immutable deployment artifact (`policy_contract.json`, `train_config.yaml`, `params/`):

```bash
python -m wam.brainco.export --weights /path/to/checkpoint.pt --resolved /path/to/resolved.yaml --output /path/to/exported_ckpt --completed-updates 2000
```

Serve through the **unified** `BrainCo-IL` Policy Inferencer boundary (auto-detects `generated_by: "Phoenix-MWA-BrainCo"` in `policy_contract.json` and delegates to `wam.deploy.policy_inferencer` with zero JAX import):

```bash
python -m openpi.deploy.policy_inferencer --checkpoint /path/to/exported_ckpt
```

`revo_deploy` speaks the exact same framed-stdio v1 protocol (`DESCRIBE -> CONTRACT`, `LOAD -> READY`, `INFER -> RESULT`, `RESET`, `CLOSE`), advertising `["standard", "rtc"]` when trained with `training_time_rtc.enabled: true`.

## 5. Tests

In your Phoenix PyTorch environment:

```bash
PYTHONPATH=src pytest -q tests/brainco tests/phoenix
PHOENIX_OPT_PRESET=final PYTHONPATH=src pytest -q tests/brainco tests/phoenix
```
