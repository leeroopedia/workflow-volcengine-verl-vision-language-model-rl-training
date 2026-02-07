"""Tests for VLM model configuration."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.vlm_config import VLMConfig, build_vlm_config


class TestVLMConfig:
    def test_default_config(self) -> None:
        cfg = VLMConfig()
        assert cfg.model_path == "Qwen/Qwen2.5-VL-7B-Instruct"
        assert cfg.is_lora is False
        assert cfg.use_remove_padding is True

    def test_lora_config(self) -> None:
        cfg = VLMConfig(lora_rank=64)
        assert cfg.is_lora is True
        overrides = cfg.to_hydra_overrides()
        assert any("lora_rank=64" in o for o in overrides)

    def test_no_lora_overrides(self) -> None:
        cfg = VLMConfig(lora_rank=0)
        overrides = cfg.to_hydra_overrides()
        assert not any("lora_rank" in o for o in overrides)

    def test_freeze_vision(self) -> None:
        cfg = VLMConfig(freeze_vision_tower=True)
        overrides = cfg.to_hydra_overrides()
        assert any("freeze_vision_tower=True" in o for o in overrides)


class TestBuildVLMConfig:
    def test_default_lr(self) -> None:
        cfg = build_vlm_config()
        assert cfg.learning_rate == 1e-6

    def test_lora_default_lr(self) -> None:
        cfg = build_vlm_config(lora_rank=64)
        assert cfg.learning_rate == 3e-6

    def test_custom_lr(self) -> None:
        cfg = build_vlm_config(learning_rate=5e-7)
        assert cfg.learning_rate == 5e-7

    def test_custom_model(self) -> None:
        cfg = build_vlm_config(model_path="Qwen/Qwen3-VL-2B")
        assert cfg.model_path == "Qwen/Qwen3-VL-2B"
