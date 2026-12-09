"""Explicit preprocessing saved with each model checkpoint."""
import numpy as np


def transform(image, mode='linear'):
    if mode == 'linear':
        return image
    if mode == 'db_clip':
        # Kuro Siwo upstream SNAP calibration outputs linear sigma0.
        # Bounds are fixed engineering choices, not fitted on validation.
        return ((np.clip(10 * np.log10(np.maximum(image, 1e-8)), -35, 5) + 35) / 40).astype(np.float32)
    raise ValueError(f'Unknown radar transform: {mode}')
