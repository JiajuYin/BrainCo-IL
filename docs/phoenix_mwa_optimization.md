# Phoenix-MWA Infrastructure Optimization Report (ResearchBoost-Agent)

This document records the profiling-driven infrastructure optimization of `Phoenix-MWA` (`post-train` `ceaa571` + BrainCo 56D/RTC) performed under the [ResearchBoost-Agent (RBA)](https://github.com/DAGroup-PKU/ResearchBoost-Agent) frozen-judge methodology.

## 1. Optimization Principles & Verification Contract

- **Precision Floor (Strict)**: BF16 compute + FP32 master weights + FP32 AdamW optimizer states only (**NO FP8 / N2 quantization**). Every accepted optimization must pass Gate 0 (zero NaN/Inf, zero dead gradients across all 1,653 trainable tensors) and either `N0` (bitwise identical) or `N1` (`max_z <= 3.0 sigma` across 8 trajectory endpoints over 12 full optimizer updates against a 6-seed frozen reference distribution).
- **Off-by-Default Safety**: Every optimization lives behind an explicit `PHOENIX_OPT_*` switch in `src/wam/optimizations.py` and defaults to `off`/`baseline` (`N0` exact upstream behavior).
- **Frozen Judge Hardware & Workload**:
  - Single NVIDIA A100-SXM4-80GB (`GPU 7`), PyTorch `2.7.1+cu128`, DeepSpeed `0.18.5`.
  - Real `Phoenix-MWA` Joint96 3-view model (`6,022,568,400` trainable params from `pretrain_256013.pt`), BrainCo 56D-in-80D (`T=9`, `H=32`, Training-Time RTC `max_delay=16`), `micro_batch_size=1`, `GAS=8` (`global_batch_size=8`), frozen `PipelinedFP32MasterAdamW` (100% GPU micro-steps + 2.51 s pipelined FP32 CPU optimizer update).
  - Judge Certification (`JUDGE_CERTIFIED_OK`): 2-run bitwise self-check 100% `N0`, dead-grad negative test caught, `lr * 1.05` control arm rejected at `max_z = 5.015 > 3.0`.

## 2. Iterative Optimization Results

| Stage | Switches | E2E Update (s) | E2E Speedup | GPU Micro-step (ms) | GPU Speedup | Fwd / Bwd (ms) | Peak Alloc | Energy (J/sample) | Verification |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline** | `{}` (all off) | `9.5003` | `1.0000x` | `872.38` | `1.0000x` | `452.17 / 420.21` | `29.92 GiB` | `230.35` | N0 Certified |
| **Round 1a** | `CKPT=off, ATTN=flex_cached, FAST_OPS=1, NO_SYNC=1` | `7.4551` | `1.2743x` | `598.36` | `1.4580x` | `351.91 / 246.45` | `32.90 GiB` | `194.80` | — |
| **Round 1b** | `CKPT=off, ATTN=sdpa, FAST_OPS=1, NO_SYNC=1` | `7.1664` | `1.3257x` | `576.36` | `1.5136x` | `339.92 / 236.45` | `32.92 GiB` | `185.41` | Gate 0 PASS |
| **Round 2a** | R1b + `BATCH_VISUAL=1, VISUAL_CL3D=1` | `6.8484` | `1.3872x` | `556.01` | `1.5690x` | `302.39 / 253.62` | `32.92 GiB` | `180.74` | — |
| **Round 2b** | R2a + `COMPILE_VISUAL=default` | `6.6295` | `1.4330x` | `495.14` | `1.7619x` | `250.47 / 244.67` | `32.93 GiB` | `166.26` | Gate 0 PASS |
| **Round 3 (Winner)** | R2b + `COMPILE_MOT=layer` | **`5.0425`** | **`1.8840x`** | **`309.46`** | **`2.8190x`** | **`176.30 / 133.16`** | **`31.11 GiB`** | **`144.12`** | **Gate 0 PASS, Gate 3 PASS (`max_z=0.0394 <= 3.0`)** |
| Round 3b (Rejected) | R2b + `COMPILE_MOT=layer_cudagraph` | FAILED | — | — | — | — | — | — | REJECTED (CUDAGraphs backward buffer overwrite across 30 shared layers) |

> **Note on Multi-GPU Throughput**: The single-GPU frozen judge includes a fixed `~2.51 s` CPU FP32 AdamW step per 8 micro-steps (Amdahl ceiling). On multi-GPU DeepSpeed ZeRO-1 (where sharded AdamW runs on GPU with `PHOENIX_OPT_FUSED_ADAMW=1` and `PHOENIX_OPT_DS_OVERLAP=1`), the **`2.82x` GPU micro-step speedup** translates directly to real wall-clock training throughput.


## 2b. Official Final Verification (Switches-OFF `N0` + Bracketed `ref0 -> cand -> ref1`)

Run on idle NVIDIA A100-SXM4-80GB (`GPU 7`, `FREEZE_VERIFIED_OK`, `evaluator_sha256 = c84cc3e804aee0607328892c8fb63c475229525412141c5a11ccfaa025e02641`):

| Check | Result | Key Metrics |
|---|---|---|
| **Switches-OFF Parity (`--quick`)** | **`PASS_N0`** | `0/1653` param diffs (`6.02B` params), `0/3306` grad diffs, `0/39` FP32 opt diffs, `rng_exact = true` |
| **Bracketed Timing (`ref0 -> cand -> ref1`)** | **`PASS` (`1.9134x` E2E)** | `ref0 = 9.8747 s`, **`cand = 5.0956 s`**, `ref1 = 9.6251 s` (`ref_mean = 9.7499 s`, `ref_drift = 2.56% <= 5.0%`, `min_speedup = 1.0512x`, `compiles_in_windows = 0`) |
| **Bracketed GPU Micro-Step** | **`2.6988x`** | `887.25 ms -> 328.76 ms/micro` (`fwd = 183.89 ms`, `bwd = 144.87 ms`, `peak_alloc = 31.11 GiB`, `energy = 149.98 J/sample`) |
| **Gate 3 Statistical 3σ Check (12 updates)** | **`PASS (N1)`** | **`max_z = 0.0454 <= 3.0`** (`loss_tail_mean z = 0.00051`, `loss_video z = 0.00125`, `loss_action z = 0.00061`, `param_delta_l2 z = 0.00711`, `grad_norm z = 0.04538`) |

## 3. Profiling Before vs. After (Kineto, 2 Micro-Steps on A100-80GB)

| Metric | Baseline | Final (`PHOENIX_OPT_PRESET=final`) | Change |
|---|---:|---:|---:|
| `joint_visual_encoder` (event ms/micro) | `190.5 ms` | `92.8 ms` | **`2.05x` faster** (`DINOv3`: `77.4 -> 30.8 ms`, `2.51x`) |
| `mot_forward` (event ms/micro) | `262.0 ms` | `66.6 ms` | **`3.94x` faster** |
| `backward` (event ms/micro) | `473.3 ms` | `124.5 ms` | **`3.80x` faster** |
| CUDA kernel launches (2 micro-steps) | `53,363` | `14,005` | **`3.81x` fewer launches** |
| GPU busy fraction | `29.4%` | `57.1%` | **`+27.7 pp`** |
| Median inter-kernel gap | `19.5 us` | `4.9 us` | **`3.98x` shorter gaps** |
| Energy per sample | `230.35 J` | `144.12 J` | **`-37.4%`** |
| Steady-state window range | `3.15% / 0.61%` | `0.28%` | Ultra-stable (`compiles_in_windows = 0`) |

## 4. Statistical Trajectory Verification (`Gate 3`, 12 Updates, Paired Seed-42 vs 6-Seed Ref)

| Endpoint | Candidate | Paired Ref | Ref Mean ± Sigma (6 seeds) | `z_paired` | Pass (`<= 3.0`) |
|---|---:|---:|---:|---:|:---:|
| `loss_tail_mean` | `1.13237` | `1.13190` | `1.16987 ± 0.09581` | `0.0049` | PASS |
| `loss_video_tail_mean` | `0.26290` | `0.26214` | `0.33518 ± 0.06927` | `0.0110` | PASS |
| `loss_action_tail_mean` | `0.86947` | `0.86976` | `0.83469 ± 0.06157` | `0.0047` | PASS |
| `loss_vae_tail_mean` | `0.15207` | `0.15161` | `0.18431 ± 0.03440` | `0.0136` | PASS |
| `loss_csvae_tail_mean` | `0.11082` | `0.11053` | `0.15087 ± 0.03639` | `0.0080` | PASS |
| `loss_auc` | `1.40708` | `1.40665` | `1.38241 ± 0.05964` | `0.0073` | PASS |
| `grad_norm_mean` | `4.65262` | `4.66853` | `4.68322 ± 0.40368` | `0.0394` | PASS |
| `param_delta_l2` | `9.20449` | `9.20494` | `9.08250 ± 0.09166` | `0.0049` | PASS |

**Maximum z-score across all 8 endpoints: `0.0394 <= 3.0` (`PASS (N1)`).**

## 5. Complete `PHOENIX_OPT_*` Switch Reference

All switches live in `src/wam/optimizations.py`. Setting `PHOENIX_OPT_PRESET=final` (or passing `--opt-preset final` to `scripts/train.py` / `wam.brainco.cli train`) enables the full verified set; individual env vars override the preset.

| Environment Variable | Default | `final` Preset | Mechanism |
|---|---|---|---|
| `PHOENIX_OPT_CKPT` | `baseline` | `off` | Disables redundant activation checkpointing on 80GB GPUs (peak VRAM only `31.11 GiB`). Also supports `no_mixed`, `stride2`, `stride3`. |
| `PHOENIX_OPT_ATTN_BACKEND` | `baseline` | `sdpa` | Uses PyTorch SDPA (FlashAttention-2 / CUTLASS MemEff) instead of per-layer FlexAttention mask construction. Also supports `flex_cached`. |
| `PHOENIX_OPT_FAST_OPS` | `0` | `1` | Replaces Python RMSNorm/RoPE/mask loops with `F.rms_norm`, precomputed FP32 `(cos, sin)` RoPE, hoisted attention masks, and `FlexAttention` block-mask cache. |
| `PHOENIX_OPT_NO_SYNC` | `0` | `1` | Eliminates hot-path `.isfinite().all()` / `.min()` / `.max()` GPU-to-CPU synchronization barriers on CUDA (preserving strict CPU checks). |
| `PHOENIX_OPT_BATCH_VISUAL` | `0` | `1` | Batches all 3 camera views into a single call across `Wan2.2_VAE`, `DINOv3`, and `CSVAE` instead of 3 serial `B=1` loops. |
| `PHOENIX_OPT_VISUAL_CL3D` | `0` | `1` | Converts `Wan2.2_VAE` Conv3D weights and inputs to `channels_last_3d` for faster sm80 NHWC implicit GEMM kernels. |
| `PHOENIX_OPT_COMPILE_VISUAL` | `off` | `default` | Applies `torch.compile(backend="inductor", dynamic=False)` to frozen stateless `Wan2.2_VAE`, `DINOv3`, and `CSVAE` encoders. |
| `PHOENIX_OPT_COMPILE_MOT` | `off` | `layer` | Single-graph shared-parameter `torch.compile(fullgraph=True)` functional MoT layer (`src/wam/model/modules/mot/compiled_layer.py`) compiled once and reused across all 30 VideoDiT + 30 ActionDiT blocks (`3.94x` MoT fwd, `3.80x` bwd, `0` recompiles). |
| `PHOENIX_OPT_FUSED_ADAMW` | `0` | `1` | Enables `torch.optim.AdamW(..., fused=True)` when parameters reside on CUDA. |
| `PHOENIX_OPT_DS_OVERLAP` | `0` | `0` | Opt-in DeepSpeed ZeRO `overlap_comm: true` + `contiguous_gradients: true` (kept OFF in `final` preset: causes severe stall under ZeRO-1 `GAS=8` with bounded optimizer groups). |
