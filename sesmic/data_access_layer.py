from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

try:
    from compute_engine_layer import (
        block_reduce_cube,
        build_pyramid_level_definitions,
        reduce_axis_values,
        reduce_trace_mask,
    )
except ImportError:
    from .compute_engine_layer import (
        block_reduce_cube,
        build_pyramid_level_definitions,
        reduce_axis_values,
        reduce_trace_mask,
    )


def _close_memmap(array: object) -> None:
    mmap_object = getattr(array, "_mmap", None)
    if mmap_object is not None:
        try:
            mmap_object.close()
        except OSError:
            pass


@dataclass(frozen=True)
class VolumePyramidLevel:
    level: int
    inline_step: int
    crossline_step: int
    sample_step: int
    shape: tuple[int, int, int]
    cube_path: str
    inline_path: str
    crossline_path: str
    sample_path: str
    trace_mask_path: str
    meta_path: str
    chunk_shape: tuple[int, int, int]

    def to_dict(self) -> dict:
        return {
            "level": int(self.level),
            "inline_step": int(self.inline_step),
            "crossline_step": int(self.crossline_step),
            "sample_step": int(self.sample_step),
            "shape": [int(value) for value in self.shape],
            "cube_path": self.cube_path,
            "inline_path": self.inline_path,
            "crossline_path": self.crossline_path,
            "sample_path": self.sample_path,
            "trace_mask_path": self.trace_mask_path,
            "meta_path": self.meta_path,
            "chunk_shape": [int(value) for value in self.chunk_shape],
        }


class ChunkedSeismicVolumePyramidStore:
    DEFAULT_CHUNK_SHAPE = (32, 32, 256)
    PYRAMID_DIR_NAME = "pyramid"
    METADATA_FILE_NAME = "pyramid_meta.json"
    OVERVIEW_DIR_NAME = "overview"
    OVERVIEW_META_FILE_NAME = "overview_meta.json"
    OVERVIEW_ABS_MAX_FILE_NAME = "overview_abs_max.npy"
    OVERVIEW_MIN_FILE_NAME = "overview_min.npy"
    OVERVIEW_MAX_FILE_NAME = "overview_max.npy"

    @classmethod
    def pyramid_root(cls, index_dir: str) -> str:
        return os.path.join(str(index_dir or "").strip(), cls.PYRAMID_DIR_NAME)

    @classmethod
    def pyramid_meta_path(cls, index_dir: str) -> str:
        return os.path.join(cls.pyramid_root(index_dir), cls.METADATA_FILE_NAME)

    @classmethod
    def overview_root(cls, index_dir: str) -> str:
        return os.path.join(str(index_dir or "").strip(), cls.OVERVIEW_DIR_NAME)

    @classmethod
    def overview_meta_path(cls, index_dir: str) -> str:
        return os.path.join(cls.overview_root(index_dir), cls.OVERVIEW_META_FILE_NAME)

    @classmethod
    def load_descriptor(cls, index_dir: str) -> dict:
        meta_path = cls.pyramid_meta_path(index_dir)
        try:
            with open(meta_path, "r", encoding="utf-8") as meta_file:
                payload = json.load(meta_file)
        except Exception:
            payload = {}
        return payload if isinstance(payload, dict) else {}

    @classmethod
    def resolve_level_entry(cls, index_dir: str, level: int = 0) -> dict:
        descriptor = cls.load_descriptor(index_dir)
        level_entries = descriptor.get("levels") if isinstance(descriptor.get("levels"), list) else []
        normalized_level = int(max(level, 0))
        for entry in level_entries:
            if isinstance(entry, dict) and int(entry.get("level", -1)) == normalized_level:
                return dict(entry)
        if normalized_level == 0:
            return {}
        return {}

    @classmethod
    def pyramid_ready(cls, index_dir: str) -> bool:
        descriptor = cls.load_descriptor(index_dir)
        level_entries = descriptor.get("levels") if isinstance(descriptor.get("levels"), list) else []
        if not level_entries:
            return False
        for entry in level_entries:
            if not isinstance(entry, dict):
                return False
            for key in ("cube_path", "inline_path", "crossline_path", "sample_path", "trace_mask_path"):
                path = str(entry.get(key) or "").strip()
                if not path or not os.path.isfile(path):
                    return False
        return True

    @classmethod
    def overview_ready(cls, index_dir: str) -> bool:
        descriptor = cls.load_descriptor(index_dir)
        overview = descriptor.get("overview") if isinstance(descriptor.get("overview"), dict) else {}
        for key in ("abs_max_path", "min_path", "max_path", "inline_path", "crossline_path"):
            path = str(overview.get(key) or "").strip()
            if not path or not os.path.isfile(path):
                return False
        return True

    @classmethod
    def storage_ready(cls, index_dir: str) -> bool:
        return cls.pyramid_ready(index_dir) and cls.overview_ready(index_dir)

    @classmethod
    def open_level_cube(cls, index_dir: str, level: int = 0, mode: str = "r") -> tuple[np.memmap, dict]:
        entry = cls.resolve_level_entry(index_dir, level)
        if not entry:
            raise ValueError(f"Missing seismic pyramid level {int(level)}.")
        shape = tuple(int(value) for value in (entry.get("shape") or [0, 0, 0])[:3])
        if len(shape) != 3 or any(size <= 0 for size in shape):
            raise ValueError(f"Invalid pyramid level shape for level {int(level)}.")
        cube = np.memmap(
            str(entry.get("cube_path") or ""),
            mode=str(mode or "r"),
            dtype=np.float32,
            shape=shape,
            order="C",
        )
        return cube, entry

    @classmethod
    def load_level_arrays(
        cls,
        index_dir: str,
        level: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        entry = cls.resolve_level_entry(index_dir, level)
        if not entry:
            raise ValueError(f"Missing seismic pyramid level {int(level)}.")
        inline_numbers = np.load(str(entry.get("inline_path") or ""), mmap_mode="r")
        crossline_numbers = np.load(str(entry.get("crossline_path") or ""), mmap_mode="r")
        samples = np.load(str(entry.get("sample_path") or ""), mmap_mode="r")
        trace_mask = np.load(str(entry.get("trace_mask_path") or ""), mmap_mode="r")
        return inline_numbers, crossline_numbers, samples, trace_mask, entry

    @classmethod
    def select_level_for_budget(
        cls,
        index_dir: str,
        *,
        target_inline_count: int,
        target_crossline_count: int,
        target_sample_count: int,
    ) -> dict:
        descriptor = cls.load_descriptor(index_dir)
        level_entries = descriptor.get("levels") if isinstance(descriptor.get("levels"), list) else []
        if not level_entries:
            return {}
        best_entry = dict(level_entries[0])
        best_score = float("inf")
        target_inline = max(int(target_inline_count), 1)
        target_crossline = max(int(target_crossline_count), 1)
        target_sample = max(int(target_sample_count), 1)
        for raw_entry in level_entries:
            if not isinstance(raw_entry, dict):
                continue
            entry = dict(raw_entry)
            shape = [int(value) for value in (entry.get("shape") or [0, 0, 0])[:3]]
            if len(shape) != 3 or any(size <= 0 for size in shape):
                continue
            score = (
                abs(shape[0] - target_inline)
                + abs(shape[1] - target_crossline)
                + abs(shape[2] - target_sample)
            )
            if shape[0] >= max(target_inline // 2, 1) and shape[1] >= max(target_crossline // 2, 1):
                score *= 0.75
            if score < best_score:
                best_entry = entry
                best_score = float(score)
        return best_entry

    @classmethod
    def load_overview_payload(cls, index_dir: str) -> dict:
        descriptor = cls.load_descriptor(index_dir)
        overview = descriptor.get("overview") if isinstance(descriptor.get("overview"), dict) else {}
        if not overview:
            return {}
        abs_max_path = str(overview.get("abs_max_path") or "").strip()
        min_path = str(overview.get("min_path") or "").strip()
        max_path = str(overview.get("max_path") or "").strip()
        inline_path = str(overview.get("inline_path") or "").strip()
        crossline_path = str(overview.get("crossline_path") or "").strip()
        if not all(os.path.isfile(path) for path in (abs_max_path, min_path, max_path, inline_path, crossline_path)):
            return {}
        values = np.load(abs_max_path, mmap_mode="r")
        value_min = np.load(min_path, mmap_mode="r")
        value_max = np.load(max_path, mmap_mode="r")
        inline_values = np.load(inline_path, mmap_mode="r")
        crossline_values = np.load(crossline_path, mmap_mode="r")
        finite_values = np.asarray(values[np.isfinite(values)], dtype=np.float32)
        return {
            "values": values,
            "value_min_grid": value_min,
            "value_max_grid": value_max,
            "inline_values": inline_values,
            "crossline_values": crossline_values,
            "display_min": float(np.min(finite_values)) if finite_values.size else 0.0,
            "display_max": float(np.max(finite_values)) if finite_values.size else 0.0,
            "meta": dict(overview),
        }

    @classmethod
    def _build_common_slice_indices_descriptor(cls, index_dir: str) -> dict:
        return {
            "inline_numbers_path": os.path.join(index_dir, "inline_numbers.npy"),
            "crossline_numbers_path": os.path.join(index_dir, "crossline_numbers.npy"),
            "samples_path": os.path.join(index_dir, "samples.npy"),
            "inline_offsets_path": os.path.join(index_dir, "inline_offsets.npy"),
            "inline_counts_path": os.path.join(index_dir, "inline_counts.npy"),
            "crossline_offsets_path": os.path.join(index_dir, "crossline_offsets.npy"),
            "crossline_counts_path": os.path.join(index_dir, "crossline_counts.npy"),
            "trace_indices_path": os.path.join(index_dir, "trace_indices.npy"),
            "trace_mask_path": os.path.join(index_dir, "trace_mask.npy"),
        }

    @classmethod
    def _build_overview_from_level0(
        cls,
        *,
        index_dir: str,
        cube_path: str,
        cube_shape: tuple[int, int, int],
        inline_path: str,
        crossline_path: str,
        trace_mask_path: str,
        chunk_shape: tuple[int, int, int],
        progress_callback=None,
    ) -> dict:
        overview_root = cls.overview_root(index_dir)
        os.makedirs(overview_root, exist_ok=True)

        def emit_progress(value: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(int(max(0, min(100, value))), str(message))

        overview_abs_max_path = os.path.join(overview_root, cls.OVERVIEW_ABS_MAX_FILE_NAME)
        overview_min_path = os.path.join(overview_root, cls.OVERVIEW_MIN_FILE_NAME)
        overview_max_path = os.path.join(overview_root, cls.OVERVIEW_MAX_FILE_NAME)
        overview_meta_path = cls.overview_meta_path(index_dir)
        inline_count, crossline_count, sample_count = [int(value) for value in cube_shape]
        cube = np.memmap(
            str(cube_path),
            mode="r",
            dtype=np.float32,
            shape=(inline_count, crossline_count, sample_count),
            order="C",
        )
        trace_mask = np.load(str(trace_mask_path), mmap_mode="r")
        try:
            overview_abs_max = np.full((inline_count, crossline_count), np.nan, dtype=np.float32)
            overview_min = np.full((inline_count, crossline_count), np.nan, dtype=np.float32)
            overview_max = np.full((inline_count, crossline_count), np.nan, dtype=np.float32)
            block_inline = max(int(chunk_shape[0]), 1)
            total_blocks = max(int(np.ceil(inline_count / block_inline)), 1)
            for block_index, inline_start in enumerate(range(0, inline_count, block_inline), start=1):
                inline_end = min(inline_start + block_inline, inline_count)
                cube_block = np.asarray(cube[inline_start:inline_end, :, :], dtype=np.float32)
                mask_block = np.asarray(trace_mask[inline_start:inline_end, :], dtype=bool)
                cube_block = np.asarray(cube_block, dtype=np.float32, copy=True)
                cube_block[~mask_block, :] = np.nan
                with np.errstate(invalid="ignore"):
                    overview_abs_max[inline_start:inline_end, :] = np.nanmax(np.abs(cube_block), axis=2).astype(np.float32)
                    overview_min[inline_start:inline_end, :] = np.nanmin(cube_block, axis=2).astype(np.float32)
                    overview_max[inline_start:inline_end, :] = np.nanmax(cube_block, axis=2).astype(np.float32)
                emit_progress(
                    int(round(block_index * 100 / total_blocks)),
                    "正在生成地震体快速显示 overview",
                )
        finally:
            _close_memmap(cube)
            _close_memmap(trace_mask)

        np.save(overview_abs_max_path, overview_abs_max)
        np.save(overview_min_path, overview_min)
        np.save(overview_max_path, overview_max)
        overview_descriptor = {
            "overview_root": overview_root,
            "abs_max_path": overview_abs_max_path,
            "min_path": overview_min_path,
            "max_path": overview_max_path,
            "inline_path": inline_path,
            "crossline_path": crossline_path,
            "shape": [inline_count, crossline_count],
            "summary_mode": "trace_abs_max",
        }
        with open(overview_meta_path, "w", encoding="utf-8") as meta_file:
            json.dump(overview_descriptor, meta_file, ensure_ascii=False, indent=2)
        overview_descriptor["meta_path"] = overview_meta_path
        return overview_descriptor

    @classmethod
    def build_from_level0(
        cls,
        *,
        index_dir: str,
        cube_path: str,
        cube_shape: tuple[int, int, int],
        inline_numbers: np.ndarray,
        crossline_numbers: np.ndarray,
        sample_values: np.ndarray,
        trace_mask: np.ndarray,
        cube_dtype: str = "float32",
        cube_order: str = "C",
        chunk_shape: tuple[int, int, int] | None = None,
        max_levels: int = 4,
        progress_callback=None,
    ) -> dict:
        resolved_chunk_shape = tuple(int(max(value, 1)) for value in (chunk_shape or cls.DEFAULT_CHUNK_SHAPE))
        pyramid_root = cls.pyramid_root(index_dir)
        os.makedirs(pyramid_root, exist_ok=True)

        def emit_progress(value: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(int(max(0, min(100, value))), str(message))

        emit_progress(0, "正在整理地震体块存储与多分辨率元数据")
        level_defs = build_pyramid_level_definitions(cube_shape, max_levels=max_levels)
        level_entries: list[VolumePyramidLevel] = []

        level0_meta_path = os.path.join(pyramid_root, "level_0.meta.json")
        level0_entry = VolumePyramidLevel(
            level=0,
            inline_step=1,
            crossline_step=1,
            sample_step=1,
            shape=tuple(int(value) for value in cube_shape),
            cube_path=str(cube_path),
            inline_path=os.path.join(index_dir, "inline_numbers.npy"),
            crossline_path=os.path.join(index_dir, "crossline_numbers.npy"),
            sample_path=os.path.join(index_dir, "samples.npy"),
            trace_mask_path=os.path.join(index_dir, "trace_mask.npy"),
            meta_path=level0_meta_path,
            chunk_shape=resolved_chunk_shape,
        )
        level_entries.append(level0_entry)
        with open(level0_meta_path, "w", encoding="utf-8") as meta_file:
            json.dump(level0_entry.to_dict(), meta_file, ensure_ascii=False, indent=2)

        current_cube = np.memmap(
            str(cube_path),
            mode="r",
            dtype=np.dtype(str(cube_dtype)),
            shape=tuple(int(value) for value in cube_shape),
            order=str(cube_order or "C"),
        )
        current_inline = np.asarray(inline_numbers, dtype=np.float64)
        current_crossline = np.asarray(crossline_numbers, dtype=np.float64)
        current_samples = np.asarray(sample_values, dtype=np.float64)
        current_mask = np.asarray(trace_mask, dtype=bool)

        try:
            level_count = max(len(level_defs) - 1, 1)
            for level_index, level_def in enumerate(level_defs[1:], start=1):
                next_inline = reduce_axis_values(current_inline, 2)
                next_crossline = reduce_axis_values(current_crossline, 2)
                next_samples = reduce_axis_values(current_samples, 2)
                next_mask = reduce_trace_mask(current_mask, 2, 2)
                next_shape = (
                    int(next_inline.size),
                    int(next_crossline.size),
                    int(next_samples.size),
                )
                if min(next_shape) <= 0:
                    break

                level_dir = os.path.join(pyramid_root, f"level_{int(level_def.level)}")
                os.makedirs(level_dir, exist_ok=True)
                next_cube_path = os.path.join(level_dir, "cube_float32.dat")
                next_inline_path = os.path.join(level_dir, "inline_numbers.npy")
                next_crossline_path = os.path.join(level_dir, "crossline_numbers.npy")
                next_sample_path = os.path.join(level_dir, "samples.npy")
                next_mask_path = os.path.join(level_dir, "trace_mask.npy")
                next_meta_path = os.path.join(level_dir, "meta.json")

                if os.path.isfile(next_cube_path):
                    os.remove(next_cube_path)

                emit_progress(
                    5 + int(((level_index - 1) / level_count) * 70),
                    f"正在构建 {int(level_def.inline_step)}/1 降采样地震体",
                )
                next_cube = np.memmap(
                    next_cube_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=next_shape,
                    order="C",
                )
                try:
                    block_inline = max(int(resolved_chunk_shape[0]), 1)
                    block_crossline = max(int(resolved_chunk_shape[1]), 1)
                    block_sample = max(int(resolved_chunk_shape[2]), 1)
                    for out_inline_start in range(0, next_shape[0], block_inline):
                        out_inline_end = min(out_inline_start + block_inline, next_shape[0])
                        in_inline_slice = slice(out_inline_start * 2, out_inline_end * 2)
                        for out_crossline_start in range(0, next_shape[1], block_crossline):
                            out_crossline_end = min(out_crossline_start + block_crossline, next_shape[1])
                            in_crossline_slice = slice(out_crossline_start * 2, out_crossline_end * 2)
                            mask_block = current_mask[in_inline_slice, in_crossline_slice]
                            for out_sample_start in range(0, next_shape[2], block_sample):
                                out_sample_end = min(out_sample_start + block_sample, next_shape[2])
                                in_sample_slice = slice(out_sample_start * 2, out_sample_end * 2)
                                cube_block = current_cube[in_inline_slice, in_crossline_slice, in_sample_slice]
                                reduced_block = block_reduce_cube(
                                    cube_block,
                                    spatial_valid_mask=mask_block,
                                    inline_factor=2,
                                    crossline_factor=2,
                                    sample_factor=2,
                                )
                                next_cube[
                                    out_inline_start:out_inline_end,
                                    out_crossline_start:out_crossline_end,
                                    out_sample_start:out_sample_end,
                                ] = reduced_block
                    next_cube.flush()
                finally:
                    _close_memmap(next_cube)

                np.save(next_inline_path, np.asarray(next_inline, dtype=np.float64))
                np.save(next_crossline_path, np.asarray(next_crossline, dtype=np.float64))
                np.save(next_sample_path, np.asarray(next_samples, dtype=np.float64))
                np.save(next_mask_path, np.asarray(next_mask, dtype=np.uint8))

                level_entry = VolumePyramidLevel(
                    level=int(level_def.level),
                    inline_step=int(level_def.inline_step),
                    crossline_step=int(level_def.crossline_step),
                    sample_step=int(level_def.sample_step),
                    shape=next_shape,
                    cube_path=next_cube_path,
                    inline_path=next_inline_path,
                    crossline_path=next_crossline_path,
                    sample_path=next_sample_path,
                    trace_mask_path=next_mask_path,
                    meta_path=next_meta_path,
                    chunk_shape=resolved_chunk_shape,
                )
                with open(next_meta_path, "w", encoding="utf-8") as meta_file:
                    json.dump(level_entry.to_dict(), meta_file, ensure_ascii=False, indent=2)
                level_entries.append(level_entry)

                current_cube = np.memmap(
                    next_cube_path,
                    mode="r",
                    dtype=np.float32,
                    shape=next_shape,
                    order="C",
                )
                current_inline = np.asarray(next_inline, dtype=np.float64)
                current_crossline = np.asarray(next_crossline, dtype=np.float64)
                current_samples = np.asarray(next_samples, dtype=np.float64)
                current_mask = np.asarray(next_mask, dtype=bool)
        finally:
            _close_memmap(current_cube)

        emit_progress(78, "正在生成快速显示 overview 与包络")
        overview_descriptor = cls._build_overview_from_level0(
            index_dir=index_dir,
            cube_path=cube_path,
            cube_shape=tuple(int(value) for value in cube_shape),
            inline_path=level0_entry.inline_path,
            crossline_path=level0_entry.crossline_path,
            trace_mask_path=level0_entry.trace_mask_path,
            chunk_shape=resolved_chunk_shape,
            progress_callback=lambda value, message: emit_progress(
                78 + int(round(float(value) * 0.22)),
                message,
            ),
        )

        pyramid_descriptor = {
            "storage_layout": "chunked_pyramid",
            "pyramid_root": pyramid_root,
            "chunk_shape": [int(value) for value in resolved_chunk_shape],
            "levels": [entry.to_dict() for entry in level_entries],
            "overview": overview_descriptor,
            "common_slice_indices": cls._build_common_slice_indices_descriptor(index_dir),
        }
        with open(cls.pyramid_meta_path(index_dir), "w", encoding="utf-8") as meta_file:
            json.dump(pyramid_descriptor, meta_file, ensure_ascii=False, indent=2)
        emit_progress(100, "地震体块存储、多分辨率金字塔与 overview 构建完成")
        return pyramid_descriptor
