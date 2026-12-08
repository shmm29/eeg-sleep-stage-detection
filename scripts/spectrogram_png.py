"""Decode the model-ready grayscale PNGs used by the ViT upload route."""

import numpy as np
from PIL import Image, UnidentifiedImageError


def read_spectrogram_png(source):
    """Return scaled grayscale pixels in their original frequency/time order."""
    try:
        with Image.open(source) as image:
            if image.format != "PNG" or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Upload a single spectrogram PNG.")
            if image.size not in {(29, 90), (224, 224)}:
                raise ValueError("Use a 29 × 90 or 224 × 224 pixel spectrogram PNG without axes or a color bar.")
            if image.mode == "L":
                pixels = np.asarray(image)
            else:
                rgba = np.asarray(image.convert("RGBA"))
                if not (np.all(rgba[..., :3] == rgba[..., :1]) and np.all(rgba[..., 3] == 255)):
                    raise ValueError("The spectrogram PNG must be opaque grayscale.")
                pixels = rgba[..., 0]
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The spectrogram PNG could not be read.") from error
    return pixels.astype(np.float32) / 255.0
