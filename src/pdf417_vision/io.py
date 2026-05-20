from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .types import ImageInput


def load_image(image: ImageInput) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return _from_ndarray(image)

    if isinstance(image, Image.Image):
        return _from_pil(image)

    path = Path(image)
    if not path.exists():
        raise FileNotFoundError(path)

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image from path: {path}")
    return bgr


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def _from_ndarray(image: np.ndarray) -> np.ndarray:
    if image.ndim not in (2, 3):
        raise ValueError(f"Unsupported ndarray shape: {image.shape}")

    if image.dtype == np.bool_:
        return (image.astype(np.uint8) * 255)

    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return image.copy()


def _from_pil(image: Image.Image) -> np.ndarray:
    pil_image = image.convert("RGB")
    rgb = np.array(pil_image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
