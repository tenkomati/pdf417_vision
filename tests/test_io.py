from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pdf417_vision.io import load_image, to_grayscale


def test_load_numpy_image() -> None:
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    loaded = load_image(image)
    assert loaded.shape == image.shape
    assert loaded.dtype == np.uint8


def test_load_pil_image() -> None:
    image = Image.new("RGB", (12, 8), color=(255, 0, 0))
    loaded = load_image(image)
    assert loaded.shape == (8, 12, 3)


def test_load_path_image(tmp_path: Path) -> None:
    image = np.full((16, 18, 3), 220, dtype=np.uint8)
    path = tmp_path / "sample.png"
    cv2.imwrite(str(path), image)
    loaded = load_image(path)
    assert loaded.shape == image.shape


def test_to_grayscale_handles_color() -> None:
    image = np.zeros((6, 7, 3), dtype=np.uint8)
    gray = to_grayscale(image)
    assert gray.shape == (6, 7)
