from __future__ import annotations

import numpy as np
from PIL import Image


IMAGE_SIZE = 64


def preprocess_observation(obs: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize an RGB observation to CHW float32 in [0, 1]."""
    if obs.ndim != 3 or obs.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB observation, got shape {obs.shape}")
    image = Image.fromarray(obs.astype(np.uint8), mode="RGB")
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.transpose(array, (2, 0, 1))


def to_uint8_hwc(frame: np.ndarray) -> np.ndarray:
    """Convert a normalized CHW or HWC frame to uint8 HWC for video output."""
    if frame.ndim != 3:
        raise ValueError(f"expected 3D frame, got shape {frame.shape}")
    if frame.shape[0] == 3:
        frame = np.transpose(frame, (1, 2, 0))
    return np.clip(frame * 255.0, 0, 255).astype(np.uint8)
