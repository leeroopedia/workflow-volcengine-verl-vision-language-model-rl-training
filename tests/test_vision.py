"""Tests for vision processing utilities."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.vision import load_image, validate_image_column

try:
    from PIL import Image

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


@pytest.mark.skipif(not PIL_AVAILABLE, reason="Pillow not installed")
class TestLoadImage:
    def test_from_pil_image(self) -> None:
        img = Image.new("RGBA", (100, 100), "red")
        result = load_image(img)
        assert result.mode == "RGB"
        assert result.size == (100, 100)

    def test_from_bytes(self) -> None:
        import io

        img = Image.new("RGB", (50, 50), "blue")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()

        result = load_image(raw)
        assert result.mode == "RGB"
        assert result.size == (50, 50)

    def test_invalid_type(self) -> None:
        with pytest.raises(TypeError):
            load_image(12345)

    def test_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path/image.png")


class TestValidateImageColumn:
    def test_valid_list(self) -> None:
        assert validate_image_column(["img1", "img2"]) is True

    def test_empty_list(self) -> None:
        assert validate_image_column([]) is False

    def test_not_a_list(self) -> None:
        assert validate_image_column("single_image") is False

    def test_too_many_images(self) -> None:
        assert validate_image_column(list(range(20)), max_images=10) is False
