"""
VLM model configuration for RL training.

Provides a configuration dataclass and builder that maps YAML parameters
to the Hydra overrides accepted by ``verl.trainer.main_ppo``.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class VLMConfig:
    """Configuration for a Vision-Language Model used in GRPO training.

    Attributes:
        model_path: HuggingFace model identifier (e.g. ``Qwen/Qwen2.5-VL-7B-Instruct``).
        use_remove_padding: Remove padding for variable-length multimodal sequences.
        use_fused_kernels: Enable fused attention/MLP kernels.
        enable_gradient_checkpointing: Trade compute for memory during backprop.
        freeze_vision_tower: If True, vision encoder weights are frozen.
        lora_rank: LoRA rank. Set to 0 to disable LoRA.
        lora_alpha: LoRA alpha scaling parameter.
        target_modules: Which linear modules to apply LoRA to.
        exclude_modules: Regex pattern for modules to exclude from LoRA.
        learning_rate: Actor optimizer learning rate.
        kl_loss_coef: KL divergence loss coefficient.
        kl_loss_type: KL loss variant (``"low_var_kl"`` recommended for VLMs).
    """

    model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    use_remove_padding: bool = True
    use_fused_kernels: bool = True
    enable_gradient_checkpointing: bool = True
    freeze_vision_tower: bool = False
    lora_rank: int = 0
    lora_alpha: int = 32
    target_modules: str = "all-linear"
    exclude_modules: str = ".*visual.*"
    learning_rate: float = 1e-6
    kl_loss_coef: float = 0.01
    kl_loss_type: str = "low_var_kl"

    @property
    def is_lora(self) -> bool:
        return self.lora_rank > 0

    def to_hydra_overrides(self) -> list[str]:
        """Convert this config to a list of Hydra CLI overrides.

        Returns:
            List of ``key=value`` strings for verl's Hydra config.
        """
        overrides = [
            f"actor_rollout_ref.model.path={self.model_path}",
            f"actor_rollout_ref.model.use_remove_padding={self.use_remove_padding}",
            f"actor_rollout_ref.model.use_fused_kernels={self.use_fused_kernels}",
            f"actor_rollout_ref.model.enable_gradient_checkpointing={self.enable_gradient_checkpointing}",
            f"actor_rollout_ref.actor.freeze_vision_tower={self.freeze_vision_tower}",
            f"actor_rollout_ref.actor.optim.lr={self.learning_rate}",
            f"actor_rollout_ref.actor.use_kl_loss=True",
            f"actor_rollout_ref.actor.kl_loss_coef={self.kl_loss_coef}",
            f"actor_rollout_ref.actor.kl_loss_type={self.kl_loss_type}",
        ]

        if self.is_lora:
            overrides.extend([
                f"actor_rollout_ref.model.lora_rank={self.lora_rank}",
                f"actor_rollout_ref.model.lora_alpha={self.lora_alpha}",
                f"actor_rollout_ref.model.target_modules={self.target_modules}",
                f"actor_rollout_ref.model.exclude_modules='{self.exclude_modules}'",
            ])

        return overrides


def build_vlm_config(
    model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    freeze_vision: bool = False,
    lora_rank: int = 0,
    learning_rate: Optional[float] = None,
) -> VLMConfig:
    """Build a VLMConfig with sensible defaults for common scenarios.

    Args:
        model_path: HuggingFace model identifier.
        freeze_vision: Whether to freeze the vision encoder.
        lora_rank: LoRA rank (0 to disable).
        learning_rate: Override learning rate. Defaults to 3e-6 for LoRA, 1e-6 otherwise.

    Returns:
        A configured VLMConfig instance.
    """
    if learning_rate is None:
        learning_rate = 3e-6 if lora_rank > 0 else 1e-6

    config = VLMConfig(
        model_path=model_path,
        freeze_vision_tower=freeze_vision,
        lora_rank=lora_rank,
        learning_rate=learning_rate,
    )

    logger.info(
        "Built VLM config: model=%s, freeze_vision=%s, lora_rank=%d, lr=%e",
        config.model_path,
        config.freeze_vision_tower,
        config.lora_rank,
        config.learning_rate,
    )

    return config
