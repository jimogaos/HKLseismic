from __future__ import annotations

import numpy as np


def axis_value_to_fractional_index(axis_values: np.ndarray, target_value: float) -> float:
    values = np.asarray(axis_values, dtype=np.float64).ravel()
    if values.size == 0 or not np.isfinite(target_value):
        return 0.0
    if values.size == 1:
        return 0.0

    ascending = float(values[0]) <= float(values[-1])
    working_values = values if ascending else values[::-1]
    target = float(target_value)
    if target <= float(working_values[0]):
        raw_index = 0.0
    elif target >= float(working_values[-1]):
        raw_index = float(working_values.size - 1)
    else:
        right_index = int(np.searchsorted(working_values, target, side="right"))
        right_index = min(max(right_index, 1), int(working_values.size - 1))
        left_index = right_index - 1
        left_value = float(working_values[left_index])
        right_value = float(working_values[right_index])
        if abs(right_value - left_value) <= 1.0e-12:
            raw_index = float(left_index)
        else:
            alpha = (target - left_value) / (right_value - left_value)
            raw_index = float(left_index) + float(alpha)
    if ascending:
        return float(raw_index)
    return float(values.size - 1) - float(raw_index)


def fractional_indices_to_axis_values(axis_values: np.ndarray, positions: np.ndarray) -> np.ndarray:
    values = np.asarray(axis_values, dtype=np.float64).ravel()
    normalized_positions = np.asarray(positions, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.asarray([], dtype=np.float64)
    if values.size == 1:
        return np.full(normalized_positions.shape, float(values[0]), dtype=np.float64)
    clipped_positions = np.clip(normalized_positions, 0.0, float(values.size - 1))
    lower_index = np.floor(clipped_positions).astype(np.int64)
    upper_index = np.clip(lower_index + 1, 0, int(values.size - 1))
    alpha = clipped_positions - lower_index.astype(np.float64)
    return ((1.0 - alpha) * values[lower_index] + alpha * values[upper_index]).astype(np.float64)
