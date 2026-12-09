"""Zero-JAX CLI dispatch for `base: phoenix_mwa` experiment YAMLs.

Allows `scripts/train.py` and `scripts/compute_norm_stats.py` to accept
Phoenix-MWA experiment files identically to `pi05`, `act`, and `diffusion`,
without importing JAX when running in a PyTorch/DeepSpeed environment.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

import yaml

PHOENIX_BASE = "phoenix_mwa"


def is_phoenix_experiment_yaml(path: str | Path) -> bool:
    """Return True if `path` is an existing YAML mapping with `base: phoenix_mwa`."""
    candidate = Path(path).expanduser()
    if candidate.suffix.lower() not in (".yaml", ".yml") or not candidate.is_file():
        return False
    try:
        payload = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(payload, dict) and str(payload.get("base", "")).strip().lower() == PHOENIX_BASE


def _extract_yaml_arg(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    """Find a YAML path passed positionally as argv[0] or via `--config-path`."""
    args = list(argv)
    if not args:
        return None, args
    if not args[0].startswith("-") and args[0].lower().endswith((".yaml", ".yml")):
        return args[0], args[1:]
    for idx, token in enumerate(args):
        if token == "--config-path" and idx + 1 < len(args):
            return args[idx + 1], args[:idx] + args[idx + 2 :]
        if token.startswith("--config-path="):
            return token.split("=", 1)[1], args[:idx] + args[idx + 1 :]
    return None, args


def _run_wam_cli(cli_argv: list[str]) -> int:
    from wam.brainco import cli as wam_cli  # noqa: PLC0415

    saved_argv = sys.argv
    sys.argv = ["wam.brainco.cli", *cli_argv]
    try:
        wam_cli.main()
        return 0
    except SystemExit as exc:
        code = exc.code
        return 0 if code is None else (int(code) if isinstance(code, int) else 1)
    finally:
        sys.argv = saved_argv


def maybe_dispatch_train_cli(argv: Sequence[str] | None = None) -> int | None:
    """Dispatch `scripts/train.py` to `wam.brainco.cli` if given a `phoenix_mwa` YAML."""
    raw = list(sys.argv[1:] if argv is None else argv)
    yaml_path, rest = _extract_yaml_arg(raw)
    if yaml_path is None or not is_phoenix_experiment_yaml(yaml_path):
        return None

    parser = argparse.ArgumentParser(
        prog="scripts/train.py <phoenix_mwa.yaml>",
        description="Unified BrainCo-IL entrypoint for Phoenix-MWA (PyTorch/DeepSpeed).",
    )
    parser.add_argument(
        "--phoenix-command",
        choices=("train", "prepare", "check", "plan"),
        default="train",
        help="Phoenix-MWA lifecycle subcommand (default: train).",
    )
    parser.add_argument("--gpus", help="Comma-separated physical GPU IDs (e.g. 0,1,2,3) for train.")
    parser.add_argument(
        "--opt-preset",
        choices=("off", "final"),
        default=None,
        help="Optional RBA-verified optimization preset (default: off; use 'final' for optimized infra).",
    )
    parser.add_argument("--smoke-updates", type=int, default=None, help="Short smoke run update count.")
    parser.add_argument("--detect-anomaly", action="store_true", help="Enable autograd anomaly detection (smoke only).")
    parser.add_argument("--text", action="store_true", help="Also precompute frozen T5 text cache during prepare.")
    parser.add_argument("--world-size", type=int, default=4, help="Target GPU count for plan.")
    parser.add_argument("--output", default=None, help="Output file path for plan.")
    parsed = parser.parse_args(rest)

    cmd = parsed.phoenix_command
    cli_argv = [cmd, yaml_path]
    if cmd == "train":
        if not parsed.gpus:
            parser.error(
                "Phoenix-MWA training requires explicit physical GPU IDs, e.g.:\n"
                f"  python scripts/train.py {yaml_path} --gpus 0,1 --opt-preset final"
            )
        cli_argv.extend(["--gpus", parsed.gpus])
        if parsed.smoke_updates is not None:
            cli_argv.extend(["--smoke-updates", str(parsed.smoke_updates)])
        if parsed.detect_anomaly:
            cli_argv.append("--detect-anomaly")
        if parsed.opt_preset is not None:
            cli_argv.extend(["--opt-preset", parsed.opt_preset])
    elif cmd == "prepare":
        if parsed.text:
            cli_argv.append("--text")
    elif cmd == "plan":
        cli_argv.extend(["--world-size", str(parsed.world_size)])
        if parsed.output:
            cli_argv.extend(["--output", parsed.output])
    return _run_wam_cli(cli_argv)


def maybe_dispatch_norm_stats_cli(argv: Sequence[str] | None = None) -> int | None:
    """Dispatch `scripts/compute_norm_stats.py` to `wam.brainco.cli prepare` for `phoenix_mwa`."""
    raw = list(sys.argv[1:] if argv is None else argv)
    yaml_path, rest = _extract_yaml_arg(raw)
    if yaml_path is None or not is_phoenix_experiment_yaml(yaml_path):
        return None

    parser = argparse.ArgumentParser(
        prog="scripts/compute_norm_stats.py --config-path <phoenix_mwa.yaml>",
        description="Prepare BrainCo LeRobot v2.1 package, normalization statistics, and optional T5 text cache.",
    )
    parser.add_argument("--text", action="store_true", help="Also build frozen UMT5-XXL CPU text embedding cache.")
    parser.add_argument("--check", action="store_true", help="Run real-data CPU validation after prepare.")
    parsed = parser.parse_args(rest)

    cli_argv = ["prepare", yaml_path]
    if parsed.text:
        cli_argv.append("--text")
    rc = _run_wam_cli(cli_argv)
    if rc != 0 or not parsed.check:
        return rc
    return _run_wam_cli(["check", yaml_path])
