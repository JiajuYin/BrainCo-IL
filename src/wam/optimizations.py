"""Opt-in runtime optimization switches for Phoenix-MWA (all off by default).

Every switch defaults to exact upstream reference behavior (N0 bitwise parity).
Individual PHOENIX_OPT_* variables override PHOENIX_OPT_PRESET.
"""
from __future__ import annotations

import os

_PRESETS: dict[str, dict[str, str]] = {
    "off": {},
    # RBA-verified optimal BF16 + FP32-master switch set (official ref->cand->ref: 1.913x E2E, 2.699x GPU micro-step, max_z=0.045 <= 3.0, switches-OFF PASS_N0).
    "final": {
        "PHOENIX_OPT_CKPT": "off",
        "PHOENIX_OPT_ATTN_BACKEND": "sdpa",
        "PHOENIX_OPT_FAST_OPS": "1",
        "PHOENIX_OPT_NO_SYNC": "1",
        "PHOENIX_OPT_BATCH_VISUAL": "1",
        "PHOENIX_OPT_VISUAL_CL3D": "1",
        "PHOENIX_OPT_COMPILE_VISUAL": "default",
        "PHOENIX_OPT_COMPILE_MOT": "layer",
        "PHOENIX_OPT_FUSED_ADAMW": "1",
        "PHOENIX_OPT_DS_OVERLAP": "1",
    },
}


def _raw(name: str, default: str = "") -> str:
    val = os.environ.get(name)
    if val is not None and val != "":
        return val.strip()
    preset = os.environ.get("PHOENIX_OPT_PRESET", "").strip().lower()
    if preset in _PRESETS and name in _PRESETS[preset]:
        return _PRESETS[preset][name]
    return default


def opt_flag(name: str, default: bool = False) -> bool:
    val = _raw(name, "")
    if not val:
        return default
    return val.lower() in {"1", "true", "yes", "on"}


def opt_str(name: str, default: str = "baseline") -> str:
    val = _raw(name, "")
    return val.lower() if val else default


def ckpt_mode() -> str:
    """baseline | off | no_mixed | stride2 | stride3"""
    return opt_str("PHOENIX_OPT_CKPT", "baseline")


def attn_backend_override() -> str:
    """baseline | sdpa | flex_cached"""
    return opt_str("PHOENIX_OPT_ATTN_BACKEND", "baseline")


def fast_ops_enabled() -> bool:
    return opt_flag("PHOENIX_OPT_FAST_OPS", False)


def no_sync_enabled() -> bool:
    return opt_flag("PHOENIX_OPT_NO_SYNC", False)


def batch_visual_enabled() -> bool:
    return opt_flag("PHOENIX_OPT_BATCH_VISUAL", False)


def visual_channels_last_enabled() -> bool:
    return opt_flag("PHOENIX_OPT_VISUAL_CL3D", False)


def compile_visual_mode() -> str:
    """off | default | reduce-overhead (or 1 -> default)"""
    val = opt_str("PHOENIX_OPT_COMPILE_VISUAL", "off")
    if val in {"1", "true", "yes", "on"}:
        return "default"
    return val


def compile_mot_mode() -> str:
    """off | layer | layer_autotune"""
    return opt_str("PHOENIX_OPT_COMPILE_MOT", "off")


def fused_adamw_enabled() -> bool:
    return opt_flag("PHOENIX_OPT_FUSED_ADAMW", False)


def ds_overlap_enabled() -> bool:
    return opt_flag("PHOENIX_OPT_DS_OVERLAP", False)


def active_switches() -> dict[str, str]:
    """Return resolved values of all optimization switches (for logging/tests)."""
    return {
        "PHOENIX_OPT_CKPT": ckpt_mode(),
        "PHOENIX_OPT_ATTN_BACKEND": attn_backend_override(),
        "PHOENIX_OPT_FAST_OPS": "1" if fast_ops_enabled() else "0",
        "PHOENIX_OPT_NO_SYNC": "1" if no_sync_enabled() else "0",
        "PHOENIX_OPT_BATCH_VISUAL": "1" if batch_visual_enabled() else "0",
        "PHOENIX_OPT_VISUAL_CL3D": "1" if visual_channels_last_enabled() else "0",
        "PHOENIX_OPT_COMPILE_VISUAL": compile_visual_mode(),
        "PHOENIX_OPT_COMPILE_MOT": compile_mot_mode(),
        "PHOENIX_OPT_FUSED_ADAMW": "1" if fused_adamw_enabled() else "0",
        "PHOENIX_OPT_DS_OVERLAP": "1" if ds_overlap_enabled() else "0",
    }
