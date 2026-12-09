"""Integration tests for Phoenix-MWA as a first-class VLA inside BrainCo-IL."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]


def test_phoenix_example_yaml_matches_brainco_schema(tmp_path):
    from wam.brainco.config import read_experiment

    example_path = REPO / "configs/experiments/phoenix_mwa.example.yaml"
    assert example_path.is_file()
    raw = yaml.safe_load(example_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["base"] == "phoenix_mwa"
    assert raw["policy"] == {
        "groups": ["left_arm", "right_arm", "left_hand", "right_hand"],
        "action_horizon": 32,
    }
    assert raw["training"]["training_time_rtc"] == {"enabled": True, "max_delay_steps": 16}

    # Replace placeholder paths with temporary files/dirs and verify strict schema check passes.
    for key in ("pretrain", "csvae", "dino"):
        p = tmp_path / f"{key}.pt"
        p.write_bytes(b"placeholder")
        raw["assets"][key] = str(p)
    common = tmp_path / "common"
    common.mkdir()
    raw["assets"]["common_root"] = str(common)
    raw["experiment"]["dataset"] = str(tmp_path / "dataset")
    raw["experiment"]["prepared"] = str(tmp_path / "prepared")
    raw["experiment"]["output"] = str(tmp_path / "output")

    cfg_path = tmp_path / "phoenix_test.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    parsed = read_experiment(cfg_path)
    assert parsed["base"] == "phoenix_mwa"
    assert parsed["experiment"]["name"] == "phoenix_mwa_revotron_revo3_56d_ah32"


def test_phoenix_dispatch_detects_only_phoenix_mwa(tmp_path, monkeypatch):
    from openpi.training import phoenix_dispatch as dispatch

    pi05_yaml = REPO / "configs/experiments/pi05.example.yaml"
    phoenix_yaml = REPO / "configs/experiments/phoenix_mwa.example.yaml"
    assert not dispatch.is_phoenix_experiment_yaml(pi05_yaml)
    assert dispatch.is_phoenix_experiment_yaml(phoenix_yaml)
    assert dispatch.maybe_dispatch_train_cli([str(pi05_yaml)]) is None
    assert dispatch.maybe_dispatch_norm_stats_cli(["--config-path", str(pi05_yaml)]) is None

    captured = []
    monkeypatch.setattr(dispatch, "_run_wam_cli", lambda argv: captured.append(list(argv)) or 0)

    rc = dispatch.maybe_dispatch_train_cli(
        [str(phoenix_yaml), "--gpus", "0,1", "--opt-preset", "final", "--smoke-updates", "5"]
    )
    assert rc == 0
    assert captured[-1] == [
        "train",
        str(phoenix_yaml),
        "--gpus",
        "0,1",
        "--smoke-updates",
        "5",
        "--opt-preset",
        "final",
    ]

    rc = dispatch.maybe_dispatch_norm_stats_cli(["--config-path", str(phoenix_yaml), "--text", "--check"])
    assert rc == 0
    assert captured[-2:] == [
        ["prepare", str(phoenix_yaml), "--text"],
        ["check", str(phoenix_yaml)],
    ]


def test_scripts_train_dispatches_phoenix_without_importing_jax(tmp_path):
    """Run scripts/train.py in a subprocess with jax blocked to confirm zero-JAX dispatch."""
    stub_dir = tmp_path / "block_jax"
    stub_dir.mkdir()
    (stub_dir / "jax.py").write_text("raise AssertionError('JAX must not be imported for phoenix_mwa!')\n")

    phoenix_yaml = REPO / "configs/experiments/phoenix_mwa.example.yaml"
    env = {
        **os.environ,
        "PYTHONPATH": f"{stub_dir}:{REPO / 'src'}",
    }
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts/train.py"), str(phoenix_yaml), "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Phoenix-MWA" in proc.stdout
    assert "--opt-preset" in proc.stdout


def test_openpi_policy_inferencer_delegates_phoenix_checkpoint(tmp_path, monkeypatch):
    from openpi.deploy import policy_inferencer as openpi_inf
    from openpi.deploy.contract import load_policy_contract
    from openpi.deploy.protocol import recv_frame, send_frame
    from wam.brainco.artifacts import make_contract
    from wam.brainco.metadata import GROUPS, SLOTS, MAPPING_VERSION, CAMERAS, write_json
    import wam.deploy.policy_inferencer as wam_inf

    # Build a valid Phoenix-MWA policy_contract.json (exact revotron/revo3 56D interface).
    raw_groups = {}
    for side in ("left", "right"):
        raw_groups[f"{side}_arm"] = [f"{side}_arm_joint{i}" for i in range(1, 8)]
        raw_groups[f"{side}_hand"] = sorted(
            [f"{side}_{f}_{j}_joint" for f in ("little", "ring", "middle", "index") for j in ("MPR", "MCP", "PIP", "DIP")]
            + [f"{side}_thumb_{j}_joint" for j in ("MCP", "PIP", "DIP", "CMP", "CMR")]
        )
    groups = {g: raw_groups[g] for g in GROUPS}
    names = [n for g in GROUPS for n in groups[g]]
    slots = [s for g in GROUPS for s in SLOTS[g]]
    interface = {
        "groups": groups,
        "names": names,
        "cameras": list(CAMERAS),
        "fps": 30.0,
        "state_indices": list(range(56)),
        "action_indices": list(range(56)),
        "raw_state_width": 56,
        "raw_action_width": 56,
        "canonical_slots": slots,
        "mapping_version": MAPPING_VERSION,
        "mapping_by_name": dict(zip(names, slots)),
        "action_semantics": "absolute_joint_position",
    }
    ckpt = tmp_path / "phoenix_ckpt"
    ckpt.mkdir()
    contract = make_contract(interface, "phoenix_unit_step10", inference_strategies=["standard", "rtc"])
    write_json(ckpt / "policy_contract.json", contract)

    # Confirm openpi.deploy.contract validates Phoenix-MWA's contract hash natively.
    loaded = load_policy_contract(ckpt)
    assert loaded["generated_by"] == "Phoenix-MWA-BrainCo"
    assert loaded["contract_hash"] == contract["contract_hash"]

    # Confirm openpi.deploy.policy_inferencer.serve delegates cleanly to wam.deploy.policy_inferencer.
    delegated = {}

    def _fake_serve(checkpoint, proto_in, proto_out):
        delegated["checkpoint"] = Path(checkpoint)
        msg = recv_frame(proto_in)
        assert msg["type"] == "DESCRIBE"
        send_frame(proto_out, {"type": "CONTRACT", "contract": loaded})
        msg2 = recv_frame(proto_in)
        assert msg2["type"] == "CLOSE"
        send_frame(proto_out, {"type": "CLOSED"})

    monkeypatch.setattr(wam_inf, "serve", _fake_serve)
    in_buf = io.BytesIO()
    out_buf = io.BytesIO()
    send_frame(in_buf, {"type": "DESCRIBE"})
    send_frame(in_buf, {"type": "CLOSE"})
    in_buf.seek(0)

    openpi_inf.serve(ckpt, protocol_in=in_buf, protocol_out=out_buf)
    out_buf.seek(0)
    r1 = recv_frame(out_buf)
    r2 = recv_frame(out_buf)
    assert delegated["checkpoint"] == ckpt.resolve()
    assert r1["type"] == "CONTRACT"
    assert r1["contract"]["generated_by"] == "Phoenix-MWA-BrainCo"
    assert r2["type"] == "CLOSED"


def test_phoenix_optimizations_default_off_and_final_preset(monkeypatch):
    from wam import optimizations as opt
    from wam.model.modules.mot.compiled_layer import get_compiled_mot_layer

    for k in list(os.environ):
        if k.startswith("PHOENIX_OPT_"):
            monkeypatch.delenv(k, raising=False)

    # Default: every switch MUST be off/baseline (N0 bitwise parity with upstream).
    defaults = opt.active_switches()
    assert defaults == {
        "PHOENIX_OPT_CKPT": "baseline",
        "PHOENIX_OPT_ATTN_BACKEND": "baseline",
        "PHOENIX_OPT_FAST_OPS": "0",
        "PHOENIX_OPT_NO_SYNC": "0",
        "PHOENIX_OPT_BATCH_VISUAL": "0",
        "PHOENIX_OPT_VISUAL_CL3D": "0",
        "PHOENIX_OPT_COMPILE_VISUAL": "off",
        "PHOENIX_OPT_COMPILE_MOT": "off",
        "PHOENIX_OPT_FUSED_ADAMW": "0",
        "PHOENIX_OPT_DS_OVERLAP": "0",
    }

    # Final preset enables the full RBA-verified switch set.
    monkeypatch.setenv("PHOENIX_OPT_PRESET", "final")
    final = opt.active_switches()
    assert final == {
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
    }

    # Individual switches override the preset.
    monkeypatch.setenv("PHOENIX_OPT_COMPILE_MOT", "off")
    assert opt.compile_mot_mode() == "off"

    # Rejected layer_cudagraph mode raises a clear ValueError.
    with pytest.raises(ValueError, match="layer_cudagraph"):
        get_compiled_mot_layer("layer_cudagraph")


def test_ds_opt_config_is_valid_json():
    ds_base = json.loads((REPO / "scripts/ds_configs/ds_joint96_posttrain_zero1.json").read_text())
    ds_opt = json.loads((REPO / "scripts/ds_configs/ds_joint96_posttrain_zero1_opt.json").read_text())
    assert ds_base["zero_optimization"]["overlap_comm"] is False
    assert ds_opt["zero_optimization"]["overlap_comm"] is True
    assert ds_opt["zero_optimization"]["contiguous_gradients"] is True
