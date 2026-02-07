#!/usr/bin/env python3
"""
Launch VLM GRPO RL training.

Main entry point for training a vision-language model using GRPO
(Group Relative Policy Optimization) via verl's distributed trainer.

Usage:
    # Train with default config (Qwen2.5-VL-7B on Geo3K, vLLM)
    python scripts/train.py --config config/default.yaml

    # Train with LoRA
    python scripts/train.py --config config/default.yaml \\
        --experiment config/experiments/geo3k_lora.yaml

    # Train with frozen vision encoder
    python scripts/train.py --config config/default.yaml \\
        --experiment config/experiments/geo3k_freeze_vision.yaml

    # Use SGLang engine
    python scripts/train.py --config config/default.yaml --engine sglang

    # Override individual parameters
    python scripts/train.py --config config/default.yaml \\
        --override trainer.total_epochs=30 \\
        --override actor_rollout_ref.actor.optim.lr=5e-7

    # Dry run (print command without executing)
    python scripts/train.py --config config/default.yaml --dry-run
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer import TrainerConfig, VLMGRPOTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to base YAML config file (e.g., config/default.yaml).",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Path to experiment-specific YAML overrides (optional).",
    )
    parser.add_argument(
        "--engine",
        default=None,
        choices=["vllm", "sglang"],
        help="Rollout engine. Overrides config value if set.",
    )
    parser.add_argument(
        "--n_gpus",
        type=int,
        default=None,
        help="Number of GPUs per node. Overrides config value if set.",
    )
    parser.add_argument(
        "--nnodes",
        type=int,
        default=None,
        help="Number of training nodes. Overrides config value if set.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra overrides (key=value). Can be repeated.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command without executing it.",
    )
    args = parser.parse_args()

    # Build overrides from experiment config and CLI flags
    overrides = list(args.override)

    if args.experiment:
        # Load experiment overrides and prepend them
        import yaml

        with open(args.experiment) as f:
            exp_cfg = yaml.safe_load(f) or {}

        def _flatten(d: dict, prefix: str = "") -> list[str]:
            items = []
            for k, v in d.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    items.extend(_flatten(v, key))
                else:
                    items.append(f"{key}={v}")
            return items

        overrides = _flatten(exp_cfg) + overrides

    # Determine engine
    engine = args.engine or "vllm"
    n_gpus = args.n_gpus or 8
    nnodes = args.nnodes or 1

    trainer_config = TrainerConfig(
        config_path=args.config,
        overrides=overrides,
        engine=engine,
        n_gpus_per_node=n_gpus,
        nnodes=nnodes,
    )

    trainer = VLMGRPOTrainer(trainer_config)

    if args.dry_run:
        cmd = trainer.dry_run()
        print("Dry-run command:")
        print(" \\\n    ".join(cmd))
        return

    trainer.run()


if __name__ == "__main__":
    main()
