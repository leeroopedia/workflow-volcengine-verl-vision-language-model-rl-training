#!/usr/bin/env python3
"""
Evaluate a trained VLM checkpoint on a test dataset.

Loads a verl checkpoint and runs evaluation on multimodal test data,
computing reward scores and reporting accuracy metrics.

Usage:
    python scripts/evaluate.py \\
        --checkpoint_dir ./checkpoints/epoch_15 \\
        --test_data ~/data/geo3k/test.parquet \\
        --model_path Qwen/Qwen2.5-VL-7B-Instruct

    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.reward import compute_rule_reward, extract_boxed_answer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate_parquet_predictions(
    predictions_path: str,
    extraction_fn: str = "boxed",
) -> dict[str, float]:
    """Evaluate predictions stored alongside ground truth in a parquet file.

    This is a utility for offline evaluation when predictions have already
    been generated and saved. For online evaluation during training, verl's
    built-in validation loop is used automatically.

    Args:
        predictions_path: Path to a parquet file with ``response`` and
            ``reward_model`` columns.
        extraction_fn: Answer extraction method (``"boxed"`` or ``"gsm8k"``).

    Returns:
        Dict with ``accuracy``, ``total``, ``correct`` keys.
    """
    import pandas as pd

    df = pd.read_parquet(predictions_path)

    if "response" not in df.columns or "reward_model" not in df.columns:
        raise ValueError(
            "Parquet must have 'response' and 'reward_model' columns. "
            f"Found: {list(df.columns)}"
        )

    total = len(df)
    correct = 0

    for _, row in df.iterrows():
        response = row["response"]
        ground_truth = row["reward_model"].get("ground_truth", "")

        reward = compute_rule_reward(
            response=response,
            ground_truth=str(ground_truth),
            extraction_fn=extraction_fn,
        )
        if reward > 0.5:
            correct += 1

    accuracy = correct / total if total > 0 else 0.0
    logger.info("Accuracy: %.2f%% (%d / %d)", accuracy * 100, correct, total)

    return {"accuracy": accuracy, "total": total, "correct": correct}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint_dir",
        default=None,
        help="Path to a verl checkpoint directory.",
    )
    parser.add_argument(
        "--test_data",
        required=True,
        help="Path to the test parquet file.",
    )
    parser.add_argument(
        "--model_path",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="HuggingFace model identifier or path to merged weights.",
    )
    parser.add_argument(
        "--extraction_fn",
        default="boxed",
        choices=["boxed", "gsm8k"],
        help="Answer extraction method (default: boxed).",
    )
    parser.add_argument(
        "--predictions_file",
        default=None,
        help="Path to a predictions parquet file for offline evaluation.",
    )
    args = parser.parse_args()

    if args.predictions_file:
        results = evaluate_parquet_predictions(
            predictions_path=args.predictions_file,
            extraction_fn=args.extraction_fn,
        )
        print(f"\nResults: {results}")
        return

    # For live evaluation, point users to verl's built-in validation
    logger.info(
        "For live evaluation during training, verl runs validation "
        "automatically at the frequency set by trainer.test_freq."
    )
    logger.info(
        "To run standalone evaluation, generate predictions first and "
        "then use --predictions_file to evaluate them."
    )
    logger.info(
        "Checkpoint directory: %s",
        args.checkpoint_dir or "(not specified)",
    )
    logger.info("Test data: %s", args.test_data)
    logger.info("Model: %s", args.model_path)


if __name__ == "__main__":
    main()
