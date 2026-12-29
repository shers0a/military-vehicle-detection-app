"""Synthetic "satellite" images with enough texture for alignment to work on."""

import cv2
import numpy as np


def make_scene(seed=0, width=600, height=600):
    """Random blobs at several sizes plus sharp rectangles, unique for every seed."""
    rng = np.random.default_rng(seed)
    scene = np.zeros((height, width), dtype=np.float32)
    for cell in (8, 16, 40):
        noise = rng.normal(0, 25, (height // cell + 1, width // cell + 1)).astype(np.float32)
        scene += cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    scene = np.clip(scene + 128, 0, 255).astype(np.uint8)
    for _ in range(60):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        w, h = (int(v) for v in rng.integers(8, 40, 2))
        cv2.rectangle(scene, (x, y), (x + w, y + h), int(rng.integers(0, 255)), -1)
    return cv2.cvtColor(scene, cv2.COLOR_GRAY2RGB)


def relight(image, seed=1):
    """Another day: different brightness, contrast and tint, plus sensor noise."""
    noise = np.random.default_rng(seed).normal(0, 6, image.shape)
    changed = 255 * (image / 255.0) ** 1.4 * 0.8 * np.array([0.9, 1.0, 1.1]) + 25 + noise
    return np.clip(changed, 0, 255).astype(np.uint8)
