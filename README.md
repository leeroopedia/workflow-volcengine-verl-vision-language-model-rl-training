# Vision-Language Model RL Training with GRPO

> Train vision-language models (VLMs) with reinforcement learning using Group Relative Policy Optimization (GRPO) on multimodal image+text tasks via the [verl](https://github.com/volcengine/verl) framework.

## Overview

### What is this?

This workflow trains vision-language models to improve their reasoning over images and text using reinforcement learning. Instead of supervised fine-tuning with human-labeled answers, it uses GRPO — a critic-free RL algorithm — to let the model learn from reward signals by generating multiple candidate responses and reinforcing the better ones.

### Why use this?

Standard supervised fine-tuning requires large amounts of labeled image-text data. RL training with GRPO lets you improve a VLM using only a reward function (e.g., "did the model get the geometry answer right?") without needing human-written reference answers for every training example. This is particularly effective for tasks where correctness can be automatically verified.

### When to use this?

Use this workflow when you have:
- A pretrained vision-language model (e.g., Qwen2.5-VL)
- A multimodal task where image+text inputs produce text outputs
- A way to score the quality of generated responses (rule-based or model-based)

**Example use cases:**
- Geometry problem solving with diagrams (Geo3K dataset)
- Visual question answering with verifiable answers
- Image captioning with quality optimization
- Chart/graph interpretation and reasoning

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPUs (8x recommended; minimum 2x for tensor parallelism)
- ~60 GB GPU memory total (for Qwen2.5-VL-7B with vLLM)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-volcengine-verl-vision-language-model-rl-training.git
cd workflow-volcengine-verl-vision-language-model-rl-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Step 1: Preprocess the Geo3K dataset
python scripts/preprocess_data.py --dataset geo3k --output_dir ~/data/geo3k

# Step 2: Launch GRPO training with default config
python scripts/train.py --config config/default.yaml

# Step 3: (Optional) Dry-run to inspect the command
python scripts/train.py --config config/default.yaml --dry-run
```

---

## Project Structure

```
workflow-volcengine-verl-vision-language-model-rl-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                       # Base training config
│   └── experiments/
│       ├── geo3k_lora.yaml                # LoRA fine-tuning variant
│       ├── geo3k_freeze_vision.yaml       # Frozen vision encoder variant
│       └── geo3k_sglang.yaml             # SGLang engine variant
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocess_geo3k.py            # Geo3K dataset preprocessing
│   │   └── preprocess_pokemon.py          # Pokemon captions preprocessing
│   ├── models/
│   │   ├── __init__.py
│   │   └── vlm_config.py                 # VLM configuration builder
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py                    # GRPO trainer orchestration
│   └── utils/
│       ├── __init__.py
│       ├── reward.py                     # Reward computation helpers
│       └── vision.py                     # Image loading utilities
├── scripts/
│   ├── preprocess_data.py                 # Data preprocessing entry point
│   ├── train.py                          # Training entry point
│   └── evaluate.py                       # Evaluation entry point
└── tests/
    ├── __init__.py
    ├── test_reward.py
    ├── test_vlm_config.py
    └── test_vision.py
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: `data/` for dataset handling, `models/` for configuration, `training/` for the training loop, and `utils/` for shared helpers. YAML configs are separated into a base config and experiment-specific overrides, following the Hydra configuration pattern that verl uses.

---

## Configuration

Training is configured via YAML files in `config/`. The base config (`config/default.yaml`) provides defaults for all parameters; experiment-specific files override only what changes.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `actor_rollout_ref.model.path` | HuggingFace model identifier | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `data.image_key` | Parquet column containing image data | `images` |
| `actor_rollout_ref.rollout.name` | Inference engine (`vllm` or `sglang`) | `vllm` |
| `actor_rollout_ref.rollout.n` | GRPO group size (responses per prompt) | `5` |
| `actor_rollout_ref.actor.optim.lr` | Actor learning rate | `1e-6` |
| `actor_rollout_ref.actor.kl_loss_coef` | KL divergence loss coefficient | `0.01` |
| `actor_rollout_ref.actor.freeze_vision_tower` | Freeze vision encoder weights | `false` |
| `actor_rollout_ref.model.lora_rank` | LoRA rank (0 = disabled) | `0` |
| `actor_rollout_ref.rollout.tensor_model_parallel_size` | Tensor parallelism degree | `2` |
| `trainer.total_epochs` | Total training epochs | `15` |
| `trainer.n_gpus_per_node` | GPUs per node | `8` |
| `data.max_prompt_length` | Maximum prompt token length | `1024` |
| `data.max_response_length` | Maximum response token length | `2048` |

### Experiment Variants

| Config File | Description |
|-------------|-------------|
| `config/default.yaml` | Full fine-tuning with vLLM on Geo3K |
| `config/experiments/geo3k_lora.yaml` | LoRA (rank 64) — lower memory, higher LR |
| `config/experiments/geo3k_freeze_vision.yaml` | Frozen vision encoder — prevents forgetting |
| `config/experiments/geo3k_sglang.yaml` | SGLang engine — alternative to vLLM |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Environment Setup

Install verl and a multimodal-capable inference engine:

```bash
pip install verl
pip install vllm    # or: pip install sglang
```

Verify GPU availability:

```bash
python -c "import torch; print(f'GPUs: {torch.cuda.device_count()}')"
```

#### 2. Data Preparation

Preprocess a multimodal dataset into verl's parquet format:

```bash
# Geo3K (geometry with diagrams)
python scripts/preprocess_data.py --dataset geo3k --output_dir ~/data/geo3k

# Pokemon (image captioning)
python scripts/preprocess_data.py --dataset pokemon --output_dir ~/data/pokemon
```

The output parquet files contain columns: `data_source`, `prompt`, `images`, `ability`, `reward_model`, `extra_info`.

#### 3. Training

```bash
# Default: full fine-tuning with vLLM
python scripts/train.py --config config/default.yaml

# LoRA training (lower memory)
python scripts/train.py --config config/default.yaml \
    --experiment config/experiments/geo3k_lora.yaml

# Frozen vision encoder
python scripts/train.py --config config/default.yaml \
    --experiment config/experiments/geo3k_freeze_vision.yaml

# Use SGLang instead of vLLM
python scripts/train.py --config config/default.yaml --engine sglang
```

#### 4. Evaluation

Evaluation runs automatically during training at the frequency set by `trainer.test_freq`. For offline evaluation:

```bash
python scripts/evaluate.py \
    --test_data ~/data/geo3k/test.parquet \
    --predictions_file ./outputs/predictions.parquet
```

### Advanced Options

**Override individual parameters:**

```bash
python scripts/train.py --config config/default.yaml \
    --override trainer.total_epochs=30 \
    --override actor_rollout_ref.actor.optim.lr=5e-7 \
    --override data.train_batch_size=256
```

**Multi-node training:**

```bash
python scripts/train.py --config config/default.yaml \
    --n_gpus 8 --nnodes 2
```

**Custom data paths:**

```bash
python scripts/train.py --config config/default.yaml \
    --override data.train_files=/path/to/train.parquet \
    --override data.val_files=/path/to/test.parquet
```

**Experiment tracking with Weights & Biases:**

```bash
export WANDB_API_KEY=your_key
python scripts/train.py --config config/default.yaml \
    --override trainer.project_name=my_vlm_project \
    --override trainer.experiment_name=run_001
```

---

## How It Works

The training loop follows these steps each epoch:

1. **Multimodal Rollout** — The VLM generates `n` candidate responses per image+text prompt using vLLM/SGLang
2. **Reward Scoring** — Each response is scored (e.g., does the extracted answer match the ground truth?)
3. **GRPO Advantage** — Advantages are computed by normalizing rewards within each group of `n` responses (no critic network needed)
4. **Policy Update** — The actor is updated using clipped PPO loss with KL regularization
5. **Validation** — Periodically evaluated on the test set

VLM-specific optimizations include:
- **Frozen vision encoder** — Optionally skip gradient computation for image features
- **Remove padding** — Efficient handling of variable-length multimodal sequences
- **Fused kernels** — Optimized attention and MLP operations
- **LoRA** — Applied only to language model layers, excluding the vision encoder

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout. Format with:

```bash
ruff check src/ tests/ scripts/
ruff format src/ tests/ scripts/
```

---

## References

- [verl](https://github.com/volcengine/verl) — Volcano Engine Reinforcement Learning for LLMs
- [verl Documentation](https://verl.readthedocs.io/en/latest/) — Official docs
- [Multi-Modal Example](https://verl.readthedocs.io/en/latest/examples/multi_modal_example.html) — verl VLM training guide
- [GRPO Paper](https://arxiv.org/abs/2402.03300) — DeepSeekMath: Group Relative Policy Optimization
- [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) — Vision-language model used in examples
- [Geometry3K](https://huggingface.co/datasets/hiyouga/geometry3k) — Geometry problem dataset with diagrams

---

## License

Apache License 2.0 — see the [verl repository](https://github.com/volcengine/verl) for the original license.
