from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PyramidLevelDefinition:
    level: int
    inline_step: int
    crossline_step: int
    sample_step: int


def build_pyramid_level_definitions(
    shape: tuple[int, int, int] | list[int],
    *,
    max_levels: int = 4,
    min_edge: int = 32,
) -> list[PyramidLevelDefinition]:
    inline_count, crossline_count, sample_count = [max(int(value), 0) for value in shape[:3]]
    level_defs = [PyramidLevelDefinition(level=0, inline_step=1, crossline_step=1, sample_step=1)]
    inline_step = 1
    crossline_step = 1
    sample_step = 1
    for level in range(1, max(int(max_levels), 1)):
        inline_count //= 2
        crossline_count //= 2
        sample_count //= 2
        if inline_count < min_edge or crossline_count < min_edge or sample_count < min_edge:
            break
        inline_step *= 2
        crossline_step *= 2
        sample_step *= 2
        level_defs.append(
            PyramidLevelDefinition(
                level=level,
                inline_step=inline_step,
                crossline_step=crossline_step,
                sample_step=sample_step,
            )
        )
    return level_defs


def reduce_axis_values(values: np.ndarray, factor: int) -> np.ndarray:
    axis_values = np.asarray(values, dtype=np.float64).reshape(-1)
    factor = max(int(factor), 1)
    if factor == 1 or axis_values.size == 0:
        return np.asarray(axis_values, dtype=np.float64)
    usable_size = (axis_values.size // factor) * factor
    if usable_size <= 0:
        return np.asarray([], dtype=np.float64)
    grouped = axis_values[:usable_size].reshape(-1, factor)
    with np.errstate(invalid="ignore"):
        return np.asarray(np.nanmean(grouped, axis=1), dtype=np.float64)


def reduce_trace_mask(mask: np.ndarray, inline_factor: int, crossline_factor: int) -> np.ndarray:
    mask_array = np.asarray(mask, dtype=bool)
    inline_factor = max(int(inline_factor), 1)
    crossline_factor = max(int(crossline_factor), 1)
    if mask_array.ndim != 2 or mask_array.size == 0:
        return np.asarray([], dtype=bool).reshape(0, 0)
    usable_inline = (mask_array.shape[0] // inline_factor) * inline_factor
    usable_crossline = (mask_array.shape[1] // crossline_factor) * crossline_factor
    if usable_inline <= 0 or usable_crossline <= 0:
        return np.asarray([], dtype=bool).reshape(0, 0)
    grouped = mask_array[:usable_inline, :usable_crossline].reshape(
        usable_inline // inline_factor,
        inline_factor,
        usable_crossline // crossline_factor,
        crossline_factor,
    )
    return np.any(grouped, axis=(1, 3))


def block_reduce_cube(
    cube_block: np.ndarray,
    *,
    spatial_valid_mask: np.ndarray | None = None,
    inline_factor: int = 2,
    crossline_factor: int = 2,
    sample_factor: int = 2,
) -> np.ndarray:
    inline_factor = max(int(inline_factor), 1)
    crossline_factor = max(int(crossline_factor), 1)
    sample_factor = max(int(sample_factor), 1)
    cube_array = np.asarray(cube_block, dtype=np.float32)
    if cube_array.ndim != 3 or cube_array.size == 0:
        return np.asarray([], dtype=np.float32).reshape(0, 0, 0)

    usable_inline = (cube_array.shape[0] // inline_factor) * inline_factor
    usable_crossline = (cube_array.shape[1] // crossline_factor) * crossline_factor
    usable_sample = (cube_array.shape[2] // sample_factor) * sample_factor
    if usable_inline <= 0 or usable_crossline <= 0 or usable_sample <= 0:
        return np.asarray([], dtype=np.float32).reshape(0, 0, 0)

    reduced_input = np.asarray(
        cube_array[:usable_inline, :usable_crossline, :usable_sample],
        dtype=np.float32,
    )
    if spatial_valid_mask is not None:
        valid_mask = np.asarray(spatial_valid_mask, dtype=bool)[:usable_inline, :usable_crossline]
        if valid_mask.shape == reduced_input.shape[:2]:
            reduced_input = np.asarray(reduced_input, dtype=np.float32, copy=True)
            reduced_input[~valid_mask, :] = np.nan

    reshaped = reduced_input.reshape(
        usable_inline // inline_factor,
        inline_factor,
        usable_crossline // crossline_factor,
        crossline_factor,
        usable_sample // sample_factor,
        sample_factor,
    )
    with np.errstate(invalid="ignore"):
        reduced = np.nanmean(reshaped, axis=(1, 3, 5))
    return np.asarray(reduced, dtype=np.float32)
