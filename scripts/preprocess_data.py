#!/usr/bin/env python3
"""
Preprocess multimodal datasets for VLM RL training.

Supports Geo3K (geometry problem solving) and Pokemon (image captioning).
Outputs verl-compatible parquet files with images, prompts, and reward config.

Usage:
    python scripts/preprocess_data.py --dataset geo3k --output_dir ~/data/geo3k
    python scripts/preprocess_data.py --dataset pokemon --output_dir ~/data/pokemon
    python scripts/preprocess_data.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preprocess_geo3k import preprocess_geo3k
from src.data.preprocess_pokemon import preprocess_pokemon

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DATASETS = {
    "geo3k": {
        "fn": preprocess_geo3k,
        "default_dir": "~/data/geo3k",
        "description": "Geometry3K — geometry problem solving with diagrams",
    },
    "pokemon": {
        "fn": preprocess_pokemon,
        "default_dir": "~/data/pokemon-gpt4o-captions",
        "description": "Pokemon GPT-4o captions — image captioning",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list(DATASETS.keys()),
        help="Which dataset to preprocess.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to save parquet files. Uses dataset-specific default if omitted.",
    )
    parser.add_argument(
        "--local_dataset_path",
        default=None,
        help="Local path to a pre-downloaded dataset (skips HuggingFace download).",
    )
    parser.add_argument(
        "--num_proc",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8).",
    )
    args = parser.parse_args()

    dataset_info = DATASETS[args.dataset]
    output_dir = args.output_dir or dataset_info["default_dir"]

    logger.info("Preprocessing dataset: %s", args.dataset)
    logger.info("Description: %s", dataset_info["description"])

    save_dir = dataset_info["fn"](
        local_save_dir=output_dir,
        local_dataset_path=args.local_dataset_path,
        num_proc=args.num_proc,
    )

    logger.info("Done. Output directory: %s", save_dir)


if __name__ == "__main__":
    main()
