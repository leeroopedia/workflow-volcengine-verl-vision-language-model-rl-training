"""
VLM GRPO Trainer — orchestrates the full RL training loop.

This module wraps verl's ``main_ppo`` entry point with VLM-specific
defaults and provides a Python API for launching training runs
programmatically.
"""

import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    """Top-level training configuration.

    Attributes:
        config_path: Path to a YAML config file (default or experiment).
        overrides: Additional Hydra overrides passed on the command line.
        engine: Rollout engine name (``"vllm"`` or ``"sglang"``).
        n_gpus_per_node: Number of GPUs per node.
        nnodes: Number of training nodes.
    """

    config_path: Optional[str] = None
    overrides: list[str] = field(default_factory=list)
    engine: str = "vllm"
    n_gpus_per_node: int = 8
    nnodes: int = 1


class VLMGRPOTrainer:
    """Orchestrates VLM GRPO training via verl's main_ppo module.

    This class reads a YAML configuration, merges any runtime overrides,
    and launches verl's PPO trainer with GRPO advantage estimation and
    VLM-specific settings.

    Example::

        trainer = VLMGRPOTrainer(TrainerConfig(
            config_path="config/default.yaml",
            engine="vllm",
            n_gpus_per_node=4,
        ))
        trainer.run()
    """

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        self._hydra_args: list[str] = []

    def _load_yaml_config(self, path: str) -> dict:
        """Load and return a YAML configuration file."""
        resolved = Path(path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Config file not found: {resolved}")

        with open(resolved) as f:
            cfg = yaml.safe_load(f)

        logger.info("Loaded config from %s", resolved)
        return cfg

    def _flatten_dict(
        self, d: dict, parent_key: str = "", sep: str = "."
    ) -> dict[str, str]:
        """Flatten a nested dict into dot-separated key=value pairs."""
        items: list[tuple[str, str]] = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep).items())
            else:
                items.append((new_key, str(v)))
        return dict(items)

    def _build_hydra_args(self) -> list[str]:
        """Build the list of Hydra override arguments for verl."""
        args: list[str] = []

        if self.config.config_path:
            cfg = self._load_yaml_config(self.config.config_path)
            flat = self._flatten_dict(cfg)
            for key, value in flat.items():
                args.append(f"{key}={value}")

        # Engine override
        args.append(f"actor_rollout_ref.rollout.name={self.config.engine}")

        # Cluster configuration
        args.append(f"trainer.n_gpus_per_node={self.config.n_gpus_per_node}")
        args.append(f"trainer.nnodes={self.config.nnodes}")

        # vLLM-specific: disable multimodal preprocessor cache
        if self.config.engine == "vllm":
            args.append(
                "+actor_rollout_ref.rollout.engine_kwargs.vllm."
                "disable_mm_preprocessor_cache=True"
            )

        # Apply user overrides last (highest priority)
        args.extend(self.config.overrides)

        return args

    def run(self) -> None:
        """Launch the VLM GRPO training run.

        Builds the command and executes ``python -m verl.trainer.main_ppo``
        with all configured Hydra overrides.
        """
        hydra_args = self._build_hydra_args()

        cmd = [
            sys.executable,
            "-m",
            "verl.trainer.main_ppo",
            "algorithm.adv_estimator=grpo",
        ] + hydra_args

        logger.info("Launching VLM GRPO training...")
        logger.info("Command: %s", " ".join(cmd))

        env = os.environ.copy()
        # verl recommended environment variables
        env.setdefault("TOKENIZERS_PARALLELISM", "true")
        env.setdefault("NCCL_DEBUG", "WARN")

        result = subprocess.run(cmd, env=env, check=False)

        if result.returncode != 0:
            logger.error("Training exited with code %d", result.returncode)
            sys.exit(result.returncode)

        logger.info("Training completed successfully.")

    def dry_run(self) -> list[str]:
        """Return the command that would be executed, without running it.

        Useful for debugging configuration issues.

        Returns:
            The full command as a list of strings.
        """
        hydra_args = self._build_hydra_args()
        cmd = [
            sys.executable,
            "-m",
            "verl.trainer.main_ppo",
            "algorithm.adv_estimator=grpo",
        ] + hydra_args
        return cmd
