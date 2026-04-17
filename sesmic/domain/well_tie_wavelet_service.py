from __future__ import annotations

import numpy as np


def wavelet_sample_count(sample_interval_ms: float, length_ms: float) -> int:
    dt_ms = max(float(sample_interval_ms), 0.25)
    wavelet_length_ms = max(float(length_ms), dt_ms * 3.0)
    half_samples = max(int(round((wavelet_length_ms / dt_ms) / 2.0)), 1)
    return int(half_samples * 2 + 1)


def normalized_trace(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(array)
    if not np.any(finite_mask):
        return np.zeros_like(array, dtype=np.float64)

    centered = array.astype(np.float64, copy=True)
    centered[finite_mask] = centered[finite_mask] - float(np.mean(centered[finite_mask]))
    amplitude = float(np.max(np.abs(centered[finite_mask])))
    if amplitude <= 1.0e-9:
        amplitude = 1.0
    centered[finite_mask] = centered[finite_mask] / amplitude
    centered[~finite_mask] = 0.0
    return centered
