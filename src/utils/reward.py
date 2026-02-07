"""
Reward computation utilities for VLM RL training.

Provides helper functions for rule-based reward computation used in
geometry problem solving and visual question answering tasks.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


def extract_boxed_answer(response: str) -> Optional[str]:
    r"""Extract the answer from a ``\boxed{...}`` expression.

    Args:
        response: The model's generated response text.

    Returns:
        The content inside ``\boxed{}``, or None if not found.

    Example::

        >>> extract_boxed_answer(r"The answer is \boxed{42}.")
        '42'
    """
    pattern = r"\\boxed\{([^}]*)\}"
    match = re.search(pattern, response)
    if match:
        return match.group(1).strip()
    return None


def extract_gsm8k_answer(response: str) -> Optional[str]:
    """Extract a numeric answer following the ``####`` marker.

    Args:
        response: The model's generated response text.

    Returns:
        The extracted numeric string, or None if not found.

    Example::

        >>> extract_gsm8k_answer("... The answer is #### 42")
        '42'
    """
    pattern = r"####\s*(\-?[0-9\.\,]+)"
    match = re.search(pattern, response)
    if match:
        return match.group(1).strip().replace(",", "")
    return None


def compute_rule_reward(
    response: str,
    ground_truth: str,
    extraction_fn: str = "boxed",
) -> float:
    """Compute a binary reward by comparing extracted answer to ground truth.

    Args:
        response: The model's generated response.
        ground_truth: The expected correct answer.
        extraction_fn: Which extraction method to use (``"boxed"`` or ``"gsm8k"``).

    Returns:
        1.0 if the extracted answer matches the ground truth, 0.0 otherwise.
    """
    if extraction_fn == "boxed":
        predicted = extract_boxed_answer(response)
    elif extraction_fn == "gsm8k":
        predicted = extract_gsm8k_answer(response)
    else:
        raise ValueError(f"Unknown extraction function: {extraction_fn}")

    if predicted is None:
        logger.debug("No answer extracted from response.")
        return 0.0

    # Normalize for comparison
    predicted_norm = predicted.strip().lower()
    truth_norm = ground_truth.strip().lower()

    match = predicted_norm == truth_norm
    logger.debug(
        "Reward: predicted=%r, truth=%r, match=%s",
        predicted_norm,
        truth_norm,
        match,
    )

    return 1.0 if match else 0.0
