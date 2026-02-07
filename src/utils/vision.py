"""
Vision processing utilities for multimodal RL training.

Provides helper functions for image loading and preprocessing that
are used during data preparation and rollout generation.
"""

import io
import logging
from pathlib import Path
from typing import Union

from PIL import Image

logger = logging.getLogger(__name__)


def load_image(source: Union[str, bytes, Path, Image.Image]) -> Image.Image:
    """Load an image from various source types and convert to RGB.

    Args:
        source: An image path (str/Path), raw bytes, or an existing PIL Image.

    Returns:
        A PIL Image in RGB mode.

    Raises:
        TypeError: If the source type is not recognized.
        FileNotFoundError: If a path is given but the file does not exist.
    """
    if isinstance(source, Image.Image):
        return source.convert("RGB")

    if isinstance(source, bytes):
        return Image.open(io.BytesIO(source)).convert("RGB")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        return Image.open(path).convert("RGB")

    raise TypeError(f"Unsupported image source type: {type(source)}")


def validate_image_column(images: list, max_images: int = 10) -> bool:
    """Check that image data in a dataset row is valid.

    Args:
        images: List of image objects from the dataset.
        max_images: Maximum expected number of images per row.

    Returns:
        True if the images appear valid.
    """
    if not isinstance(images, list):
        logger.warning("Expected list of images, got %s", type(images))
        return False

    if len(images) == 0:
        logger.warning("Empty image list.")
        return False

    if len(images) > max_images:
        logger.warning(
            "Unexpectedly many images (%d > %d).", len(images), max_images
        )
        return False

    return True
