# Main.py Phase 1 Decomposition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce `main.py` size and coupling in a low-risk first phase by extracting two pure-function subdomains into canonical domain modules, then rewiring `main.py` to consume those modules instead of keeping duplicate implementations.

**Architecture:** This phase does not redesign the application shell or UI classes. It finishes the modularization pattern that already exists in `domain/` by making `domain/shared_utils.py` the single source of truth for generic pure helpers, and `domain/well_tie_wavelet_service.py` the single source of truth for wavelet/correlation math. `main.py` stays behaviorally stable by switching from local helper bodies to imported aliases, so the call sites do not need to change.

**Tech Stack:** Python 3.13, PyQt6, NumPy, standard library `unittest`, PowerShell, existing `domain/*` package layout

---

## File Map

- Create: `tests/conftest.py`
  Ensures the repo root is importable during tests without packaging changes.

- Create: `tests/domain/test_shared_utils.py`
  Locks down generic numeric conversion, notes JSON handling, and numpy-safe serialization behavior.

- Create: `tests/test_main_shared_helper_aliases.py`
  Verifies that `main.py` delegates shared helper functions to `domain.shared_utils` instead of keeping duplicate implementations.

- Create: `tests/domain/test_well_tie_wavelet_service.py`
  Covers extracted pure wavelet/correlation math before it is wired into `main.py`.

- Create: `tests/test_main_wavelet_aliases.py`
  Verifies that `main.py` delegates wavelet math helpers to `domain.well_tie_wavelet_service`.

- Modify: `domain/shared_utils.py`
  Promote it into the canonical home for generic pure helpers used across `main.py` and `domain/*`.

- Modify: `domain/storage_dataset_service.py`
  Replace duplicated helper implementations with imports from `domain.shared_utils`.

- Modify: `domain/seismic_slice_service.py`
  Replace duplicated numeric conversion helpers with imports from `domain.shared_utils`.

- Modify: `domain/well_tie_wavelet_service.py`
  Promote it into the canonical home for wavelet normalization, correlation, zero-phase estimation, convolution-matrix construction, and spectrum estimation.

- Modify: `main.py`
  Replace duplicate helper bodies with imported aliases for the two chosen subdomains.

## Scope Guardrails

- In scope:
  Shared pure helpers and wavelet/correlation pure math only.

- In scope:
  Tests and smoke verifications that make this refactor safe to repeat.

- Out of scope:
  UI classes, dialog classes, worker orchestration, database manager behavior, rendering widgets, and bulk file moves beyond the two selected subdomains.

### Task 1: Create the shared helper safety net

**Files:**
- Create: `tests/conftest.py`
- Create: `tests/domain/test_shared_utils.py`
- Modify: `domain/shared_utils.py`

- [ ] **Step 1: Write the failing test harness and shared-utils regression tests**

```python
# tests/conftest.py
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
```

```python
# tests/domain/test_shared_utils.py
from __future__ import annotations

import unittest

import numpy as np

from domain.shared_utils import (
    json_safe_value,
    merge_import_notes,
    parse_notes_json,
    payload_get,
    safe_float,
    safe_int,
    stable_json_signature,
)


class SharedUtilsTests(unittest.TestCase):
    def test_safe_float_and_safe_int_handle_invalid_values(self) -> None:
        self.assertEqual(safe_float("1.25"), 1.25)
        self.assertIsNone(safe_float("abc"))
        self.assertEqual(safe_int("7"), 7)
        self.assertEqual(safe_int(" bad ", 3), 3)

    def test_payload_get_supports_dict_and_mapping_like_objects(self) -> None:
        class RowLike(dict):
            pass

        payload = RowLike(answer=42)
        self.assertEqual(payload_get(payload, "answer"), 42)
        self.assertEqual(payload_get(payload, "missing", "fallback"), "fallback")

    def test_parse_and_merge_notes_round_trip(self) -> None:
        merged = merge_import_notes('{"source":"raw"}', imported_by="test", count=2)
        self.assertEqual(
            parse_notes_json(merged),
            {"source": "raw", "imported_by": "test", "count": 2},
        )

    def test_json_safe_value_converts_numpy_values(self) -> None:
        payload = {
            "vector": np.asarray([1, 2], dtype=np.int64),
            "scalar": np.float64(3.5),
        }
        self.assertEqual(
            json_safe_value(payload),
            {"vector": [1, 2], "scalar": 3.5},
        )

    def test_stable_json_signature_ignores_dict_order(self) -> None:
        left = {"b": np.int64(2), "a": [1, 2, 3]}
        right = {"a": [1, 2, 3], "b": 2}
        self.assertEqual(stable_json_signature(left), stable_json_signature(right))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the targeted test to verify it fails before the helper expansion**

Run:

```powershell
python -m unittest tests.domain.test_shared_utils.SharedUtilsTests.test_parse_and_merge_notes_round_trip -v
```

Expected: `ERROR` with `ImportError: cannot import name 'parse_notes_json' from 'domain.shared_utils'`

- [ ] **Step 3: Expand `domain/shared_utils.py` into the canonical helper module**

```python
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


def safe_float(value: object) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def safe_int(value: object, default: int | None = None) -> int | None:
    try:
        if value is None:
            return default
        return int(str(value).strip())
    except Exception:
        return default


def payload_get(payload: object, key: str, default: Any = None):
    if isinstance(payload, dict):
        return payload.get(key, default)

    getter = getattr(payload, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except Exception:
            return default

    try:
        return payload[key]
    except Exception:
        return default


def parse_notes_json(notes_json: str) -> dict:
    try:
        parsed = json.loads(notes_json or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def merge_import_notes(notes_json: str, **extra_values) -> str:
    notes_payload = parse_notes_json(notes_json)
    notes_payload.update(extra_values)
    return json.dumps(notes_payload, ensure_ascii=False)


def json_safe_value(value: object):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def stable_json_signature(payload: object) -> str:
    serialized = json.dumps(
        json_safe_value(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()
```

- [ ] **Step 4: Run the full shared-utils test file and confirm it passes**

Run:

```powershell
python -m unittest tests.domain.test_shared_utils -v
```

Expected: `OK` with 5 passing tests

- [ ] **Step 5: Commit the shared helper safety net**

```powershell
git add domain/shared_utils.py tests/conftest.py tests/domain/test_shared_utils.py
git commit -m "test: cover shared domain helpers"
```

### Task 2: Route generic helpers through `domain/shared_utils`

**Files:**
- Create: `tests/test_main_shared_helper_aliases.py`
- Modify: `domain/storage_dataset_service.py`
- Modify: `domain/seismic_slice_service.py`
- Modify: `main.py:174-234`
- Modify: `main.py:470-754`
- Modify: `main.py:8233-8288`

- [ ] **Step 1: Write the failing alias test for `main.py` shared helpers**

```python
# tests/test_main_shared_helper_aliases.py
from __future__ import annotations

import unittest

import main
from domain.shared_utils import (
    json_safe_value,
    merge_import_notes,
    parse_notes_json,
    payload_get,
    safe_float,
    safe_int,
    stable_json_signature,
)


class MainSharedHelperAliasTests(unittest.TestCase):
    def test_main_aliases_shared_helpers(self) -> None:
        self.assertIs(main._safe_float, safe_float)
        self.assertIs(main._safe_int, safe_int)
        self.assertIs(main._payload_get, payload_get)
        self.assertIs(main._parse_notes_json, parse_notes_json)
        self.assertIs(main._merge_import_notes, merge_import_notes)
        self.assertIs(main._json_safe_value, json_safe_value)
        self.assertIs(main._stable_json_signature, stable_json_signature)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the alias test to verify `main.py` still owns duplicate helper implementations**

Run:

```powershell
python -m unittest tests.test_main_shared_helper_aliases.MainSharedHelperAliasTests.test_main_aliases_shared_helpers -v
```

Expected: `FAIL` with an `AssertionError` showing `main._safe_float` is not `domain.shared_utils.safe_float`

- [ ] **Step 3: Replace duplicated shared helpers in `domain/*` and `main.py` with imports and aliases**

```python
# domain/storage_dataset_service.py
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from .shared_utils import merge_import_notes, parse_notes_json, payload_get, safe_float


def _sanitize_file_component(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in value.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "seismic_dataset"


def _make_unique_directory(path: str) -> str:
    if not os.path.exists(path):
        return path
    index = 1
    while True:
        candidate = f"{path}_{index}"
        if not os.path.exists(candidate):
            return candidate
        index += 1


def _normalize_well_location_records(records: object) -> list[dict]:
    if not isinstance(records, list):
        return []
    normalized_records: list[dict] = []
    for record in records:
        if isinstance(record, dict):
            normalized_records.append(dict(record))
    return normalized_records


def _write_well_location_cache_records(records: list[dict], json_path: str, npz_path: str) -> None:
    normalized_records = _normalize_well_location_records(records)
    if json_path:
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as cache_file:
            json.dump(normalized_records, cache_file, ensure_ascii=False, indent=2)

    if npz_path:
        os.makedirs(os.path.dirname(npz_path), exist_ok=True)
        names: list[str] = []
        x_values: list[float] = []
        y_values: list[float] = []
        for record in normalized_records:
            well_name = str(record.get("well_name") or "").strip()
            x_value = safe_float(record.get("x"))
            y_value = safe_float(record.get("y"))
            if not well_name or x_value is None or y_value is None:
                continue
            names.append(well_name)
            x_values.append(float(x_value))
            y_values.append(float(y_value))
        np.savez_compressed(
            npz_path,
            well_name=np.asarray(names, dtype=str),
            x=np.asarray(x_values, dtype=np.float64),
            y=np.asarray(y_values, dtype=np.float64),
        )


def resolve_well_location_cache_paths(dataset_payload: dict) -> dict[str, str]:
    notes_payload = parse_notes_json(payload_get(dataset_payload, "notes", ""))
    dataset_dir = str(notes_payload.get("dataset_dir") or "").strip()
    json_path = str(notes_payload.get("wells_cache_json_path") or "").strip()
    npz_path = str(notes_payload.get("wells_cache_npz_path") or "").strip()
    if dataset_dir:
        if not json_path:
            json_path = os.path.join(dataset_dir, "wells.json")
        if not npz_path:
            npz_path = os.path.join(dataset_dir, "wells_xy.npz")
    return {
        "dataset_dir": dataset_dir,
        "json_path": json_path,
        "npz_path": npz_path,
    }


def resolve_horizon_cache_paths(dataset_payload: dict) -> dict[str, str]:
    notes_payload = parse_notes_json(payload_get(dataset_payload, "notes", ""))
    dataset_dir = str(notes_payload.get("dataset_dir") or "").strip()
    points_json_path = str(notes_payload.get("points_json_path") or "").strip()
    if dataset_dir and not points_json_path:
        points_json_path = os.path.join(dataset_dir, "horizon_points.json")
    return {
        "dataset_dir": dataset_dir,
        "points_json_path": points_json_path,
    }


def resolve_seismic_slice_cache_paths(dataset_payload: dict) -> dict[str, str]:
    notes_payload = parse_notes_json(payload_get(dataset_payload, "notes", ""))
    dataset_dir = str(notes_payload.get("dataset_dir") or "").strip()
    grid_npz_path = str(notes_payload.get("grid_npz_path") or "").strip()
    dataset_meta_path = str(notes_payload.get("dataset_meta_path") or "").strip()
    if dataset_dir and not grid_npz_path:
        grid_npz_path = os.path.join(dataset_dir, "slice_grid.npz")
    if dataset_dir and not dataset_meta_path:
        dataset_meta_path = os.path.join(dataset_dir, "dataset_meta.json")
    return {
        "dataset_dir": dataset_dir,
        "grid_npz_path": grid_npz_path,
        "dataset_meta_path": dataset_meta_path,
    }


def prepare_well_location_storage(workspace_root: str, project_id: int, payload: dict) -> dict:
    metadata = dict(payload)
    source_path = str(metadata.get("file_path") or "").strip()
    dataset_name = str(metadata.get("name") or "").strip() or "well_locations"

    project_dir = os.path.join(workspace_root, "well_location", f"project_{int(project_id)}")
    os.makedirs(project_dir, exist_ok=True)
    dataset_dir = _make_unique_directory(os.path.join(project_dir, _sanitize_file_component(dataset_name)))
    os.makedirs(dataset_dir, exist_ok=True)

    managed_file_path = ""
    try:
        if source_path and os.path.isfile(source_path):
            source_ext = os.path.splitext(source_path)[1] or ".txt"
            managed_file_path = os.path.join(dataset_dir, f"source{source_ext}")
            shutil.copy2(source_path, managed_file_path)

        records = _normalize_well_location_records(json.loads(metadata.get("wells_json") or "[]"))
        wells_json_path = os.path.join(dataset_dir, "wells.json")
        wells_npz_path = os.path.join(dataset_dir, "wells_xy.npz")
        _write_well_location_cache_records(records, wells_json_path, wells_npz_path)

        dataset_meta = {
            "name": dataset_name,
            "source_file_path": source_path,
            "managed_file_path": managed_file_path,
            "dataset_dir": dataset_dir,
            "wells_cache_json_path": wells_json_path,
            "wells_cache_npz_path": wells_npz_path,
            "well_count": int(metadata.get("well_count", len(records))),
        }
        with open(os.path.join(dataset_dir, "dataset_meta.json"), "w", encoding="utf-8") as meta_file:
            json.dump(dataset_meta, meta_file, ensure_ascii=False, indent=2)

        metadata["file_path"] = managed_file_path or source_path
        metadata["notes"] = merge_import_notes(
            metadata.get("notes", ""),
            source_file_path=source_path,
            managed_file_path=managed_file_path,
            dataset_dir=dataset_dir,
            wells_cache_json_path=wells_json_path,
            wells_cache_npz_path=wells_npz_path,
            imported_by="well_location_storage",
        )
        return metadata
    except Exception:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise
```

```python
# domain/seismic_slice_service.py
from __future__ import annotations

from .shared_utils import safe_float, safe_int


def build_interval_count_sequence(
    start_ms: float,
    interval_ms: float,
    slice_count: int,
    *,
    max_count: int = 401,
) -> list[float]:
    count_value = int(safe_int(slice_count, 0) or 0)
    if count_value <= 0:
        raise ValueError("slice_count must be greater than zero")
    if count_value > int(max_count):
        raise ValueError("slice_count is too large")

    start_value = float(safe_float(start_ms) or 0.0)
    step_value = float(safe_float(interval_ms) or 0.0)
    if count_value > 1 and abs(step_value) <= 1.0e-6:
        raise ValueError("interval_ms cannot be zero when slice_count is greater than one")

    values: list[float] = []
    current_value = start_value
    for _ in range(count_value):
        values.append(round(float(current_value), 6))
        current_value += step_value
    return values


def compose_batch_slice_name(base_name: str, suffix_text: str, *, single_slice: bool = False) -> str:
    normalized_base = str(base_name or "").strip() or "seismic_slice"
    normalized_suffix = str(suffix_text or "").strip()
    if single_slice or not normalized_suffix:
        return normalized_base
    if normalized_base.endswith("slice"):
        return f"{normalized_base}_{normalized_suffix}"
    return f"{normalized_base}_{normalized_suffix}_slice"
```

```python
# main.py (import block and alias block only)
try:
    from domain.shared_utils import (
        json_safe_value as _shared_json_safe_value,
        merge_import_notes as _shared_merge_import_notes,
        parse_notes_json as _shared_parse_notes_json,
        payload_get as _shared_payload_get,
        safe_float as _shared_safe_float,
        safe_int as _shared_safe_int,
        stable_json_signature as _shared_stable_json_signature,
    )
except ImportError:
    from .domain.shared_utils import (
        json_safe_value as _shared_json_safe_value,
        merge_import_notes as _shared_merge_import_notes,
        parse_notes_json as _shared_parse_notes_json,
        payload_get as _shared_payload_get,
        safe_float as _shared_safe_float,
        safe_int as _shared_safe_int,
        stable_json_signature as _shared_stable_json_signature,
    )

_merge_import_notes = _shared_merge_import_notes
_parse_notes_json = _shared_parse_notes_json
_payload_get = _shared_payload_get
_safe_float = _shared_safe_float
_safe_int = _shared_safe_int
_json_safe_value = _shared_json_safe_value
_stable_json_signature = _shared_stable_json_signature
```

Delete the duplicated local helper definitions in these sections once the aliases are in place:

- `main.py:470-480`
- `main.py:621-698`
- `main.py:730-754`
- `main.py:8233-8288`

- [ ] **Step 4: Run the refactor verifications for shared helper routing**

Run:

```powershell
python -m unittest tests.domain.test_shared_utils tests.test_main_shared_helper_aliases -v
python -m py_compile main.py domain/shared_utils.py domain/storage_dataset_service.py domain/seismic_slice_service.py tests/test_main_shared_helper_aliases.py
```

Expected: all tests pass and `py_compile` exits with code `0`

- [ ] **Step 5: Commit the shared-helper routing change**

```powershell
git add main.py domain/storage_dataset_service.py domain/seismic_slice_service.py tests/test_main_shared_helper_aliases.py
git commit -m "refactor: route shared helpers through domain module"
```

### Task 3: Extract the wavelet math cluster into `domain/well_tie_wavelet_service`

**Files:**
- Create: `tests/domain/test_well_tie_wavelet_service.py`
- Modify: `domain/well_tie_wavelet_service.py`

- [ ] **Step 1: Write the failing tests for the wavelet math cluster**

```python
# tests/domain/test_well_tie_wavelet_service.py
from __future__ import annotations

import unittest

import numpy as np

from domain.well_tie_wavelet_service import (
    build_convolution_design_matrix,
    estimate_wavelet_spectrum,
    estimate_zero_phase_wavelet_from_autocorrelation,
    normalized_trace,
    pearson_trace_correlation,
    wavelet_sample_count,
)


class WellTieWaveletServiceTests(unittest.TestCase):
    def test_wavelet_sample_count_returns_odd_length(self) -> None:
        sample_count = wavelet_sample_count(2.0, 20.0)
        self.assertEqual(sample_count % 2, 1)
        self.assertGreaterEqual(sample_count, 11)

    def test_normalized_trace_centers_and_zeroes_nonfinite_values(self) -> None:
        result = normalized_trace(np.asarray([1.0, np.nan, 3.0], dtype=np.float64))
        self.assertEqual(result.shape, (3,))
        self.assertAlmostEqual(float(result[1]), 0.0, places=7)
        self.assertAlmostEqual(float(np.mean(result[[0, 2]])), 0.0, places=7)

    def test_pearson_trace_correlation_detects_perfect_alignment(self) -> None:
        left = np.asarray([0.0, 1.0, 0.0, -1.0, 0.0], dtype=np.float64)
        right = np.asarray([0.0, 2.0, 0.0, -2.0, 0.0], dtype=np.float64)
        self.assertAlmostEqual(pearson_trace_correlation(left, right), 1.0, places=7)

    def test_autocorrelation_wavelet_is_symmetric_and_normalized(self) -> None:
        seismic_window = np.sin(np.linspace(0.0, 8.0 * np.pi, 128)) + 0.25 * np.cos(np.linspace(0.0, 4.0 * np.pi, 128))
        sample_count = wavelet_sample_count(2.0, 32.0)
        wavelet = estimate_zero_phase_wavelet_from_autocorrelation(
            seismic_window,
            sample_count,
            regularization=0.01,
            sample_interval_ms=2.0,
            smoothing_hz=8.0,
        )
        self.assertEqual(wavelet.shape, (sample_count,))
        self.assertAlmostEqual(float(np.max(np.abs(wavelet))), 1.0, places=6)
        self.assertTrue(np.allclose(wavelet, wavelet[::-1], atol=1.0e-6))

    def test_design_matrix_and_spectrum_shapes_are_stable(self) -> None:
        reflectivity = np.asarray([0.0, 1.0, 0.0, -1.0, 0.0], dtype=np.float64)
        design_matrix = build_convolution_design_matrix(reflectivity, 3)
        freq_hz, amplitude, dominant_hz = estimate_wavelet_spectrum(np.asarray([0.0, 1.0, 0.0]), 2.0)
        self.assertEqual(design_matrix.shape, (5, 3))
        self.assertEqual(freq_hz.shape, amplitude.shape)
        self.assertGreaterEqual(dominant_hz, 0.0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run one wavelet-service test to verify the missing API fails first**

Run:

```powershell
python -m unittest tests.domain.test_well_tie_wavelet_service.WellTieWaveletServiceTests.test_autocorrelation_wavelet_is_symmetric_and_normalized -v
```

Expected: `ERROR` with `ImportError: cannot import name 'estimate_zero_phase_wavelet_from_autocorrelation'`

- [ ] **Step 3: Promote `domain/well_tie_wavelet_service.py` into the canonical wavelet math module**

```python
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


def pearson_trace_correlation(left_values: np.ndarray, right_values: np.ndarray) -> float:
    left = np.asarray(left_values, dtype=np.float64)
    right = np.asarray(right_values, dtype=np.float64)
    valid_mask = np.isfinite(left) & np.isfinite(right)
    if int(np.count_nonzero(valid_mask)) < 3:
        return 0.0
    left = left[valid_mask]
    right = right[valid_mask]
    left = left - float(np.mean(left))
    right = right - float(np.mean(right))
    left_scale = float(np.linalg.norm(left))
    right_scale = float(np.linalg.norm(right))
    if left_scale <= 1.0e-9 or right_scale <= 1.0e-9:
        return 0.0
    return float(np.dot(left, right) / (left_scale * right_scale))


def crop_zero_phase_wavelet(candidate_wavelet: np.ndarray, wavelet_sample_total: int) -> np.ndarray:
    zero_phase_wavelet = np.asarray(candidate_wavelet, dtype=np.float64).reshape(-1)
    sample_count = max(int(wavelet_sample_total), 1)
    center_index = int(zero_phase_wavelet.size // 2)
    half_samples = int(sample_count // 2)
    start_index = center_index - half_samples
    end_index = center_index + half_samples + 1
    clip_start = max(start_index, 0)
    clip_end = min(end_index, zero_phase_wavelet.size)
    wavelet = np.asarray(zero_phase_wavelet[clip_start:clip_end], dtype=np.float64)
    pad_before = max(0, 0 - start_index)
    pad_after = max(0, end_index - zero_phase_wavelet.size)
    if pad_before or pad_after:
        wavelet = np.pad(
            wavelet,
            (int(pad_before), int(pad_after)),
            mode="constant",
            constant_values=0.0,
        )
    if wavelet.size != sample_count:
        wavelet = np.pad(
            wavelet[:sample_count],
            (0, max(sample_count - int(wavelet.size), 0)),
            mode="constant",
            constant_values=0.0,
        )
    if wavelet.size > 2:
        wavelet = wavelet * np.hanning(wavelet.size)
    wavelet = 0.5 * (wavelet + wavelet[::-1])
    peak_amplitude = float(np.max(np.abs(wavelet))) if wavelet.size else 0.0
    if peak_amplitude <= 1.0e-12:
        raise ValueError("Failed to obtain a valid wavelet result.")
    return np.asarray(wavelet / peak_amplitude, dtype=np.float64)


def smooth_spectrum_by_frequency(
    amplitude_spectrum: np.ndarray,
    frequency_axis: np.ndarray,
    smoothing_hz: float,
) -> np.ndarray:
    spectrum = np.asarray(amplitude_spectrum, dtype=np.float64).reshape(-1)
    frequencies = np.asarray(frequency_axis, dtype=np.float64).reshape(-1)
    smoothing_value = max(float(smoothing_hz), 0.0)
    if spectrum.size < 3 or frequencies.size != spectrum.size or smoothing_value <= 1.0e-9:
        return spectrum.astype(np.float64, copy=True)

    positive_frequencies = np.diff(frequencies)
    positive_frequencies = positive_frequencies[np.isfinite(positive_frequencies) & (positive_frequencies > 1.0e-9)]
    if positive_frequencies.size == 0:
        return spectrum.astype(np.float64, copy=True)

    frequency_step = float(np.median(positive_frequencies))
    sigma_bins = max(smoothing_value / max(frequency_step, 1.0e-9), 1.0) / 2.355
    radius = max(int(np.ceil(3.0 * sigma_bins)), 1)
    kernel_axis = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * np.square(kernel_axis / max(sigma_bins, 1.0e-6)))
    kernel_sum = float(np.sum(kernel))
    if kernel_sum <= 1.0e-12:
        return spectrum.astype(np.float64, copy=True)
    kernel = kernel / kernel_sum
    return np.asarray(np.convolve(spectrum, kernel, mode="same"), dtype=np.float64)


def build_zero_phase_wavelet_from_amplitude_spectrum(
    amplitude_spectrum: np.ndarray,
    fft_size: int,
    wavelet_sample_total: int,
) -> np.ndarray:
    spectrum = np.asarray(amplitude_spectrum, dtype=np.float64).reshape(-1)
    spectrum = np.clip(spectrum, 0.0, None)
    peak_amplitude = float(np.max(spectrum)) if spectrum.size else 0.0
    if peak_amplitude <= 1.0e-12:
        raise ValueError("Target amplitude spectrum energy is too low to generate wavelet.")
    normalized_spectrum = spectrum / peak_amplitude
    zero_phase_wavelet = np.fft.fftshift(np.fft.irfft(normalized_spectrum, n=max(int(fft_size), 8))).astype(np.float64)
    return crop_zero_phase_wavelet(zero_phase_wavelet, int(wavelet_sample_total))


def estimate_zero_phase_wavelet_from_autocorrelation(
    seismic_window: np.ndarray,
    wavelet_sample_total: int,
    regularization: float,
    sample_interval_ms: float,
    smoothing_hz: float = 0.0,
) -> np.ndarray:
    trace = np.asarray(seismic_window, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(trace)
    trace = trace[finite_mask]
    if trace.size < 8:
        raise ValueError("Too few valid seismic-window samples for autocorrelation wavelet.")
    trace = trace - float(np.mean(trace))
    if not np.any(np.abs(trace) > 1.0e-12):
        raise ValueError("Seismic-window energy is too low to generate autocorrelation wavelet.")

    autocorrelation = np.correlate(trace, trace, mode="full").astype(np.float64)
    peak_autocorrelation = float(np.max(np.abs(autocorrelation))) if autocorrelation.size else 0.0
    if peak_autocorrelation <= 1.0e-12:
        raise ValueError("Autocorrelation result has no valid energy.")
    autocorrelation = autocorrelation / peak_autocorrelation

    target_size = max(int(autocorrelation.size), int(wavelet_sample_total), 8)
    fft_size = 1 << max(int(np.ceil(np.log2(float(target_size)))), 3)
    power_spectrum = np.real(np.fft.rfft(autocorrelation, n=fft_size))
    power_spectrum = np.clip(power_spectrum, 0.0, None)
    max_power = float(np.max(power_spectrum)) if power_spectrum.size else 0.0
    if max_power <= 1.0e-12:
        raise ValueError("Autocorrelation spectrum energy is too low to generate wavelet.")

    stabilization_floor = max(float(regularization), 0.0) * max_power
    if stabilization_floor > 0.0:
        power_spectrum = np.maximum(power_spectrum, stabilization_floor)

    amplitude_spectrum = np.sqrt(power_spectrum).astype(np.float64)
    frequency_axis = np.fft.rfftfreq(fft_size, d=max(float(sample_interval_ms), 0.25) / 1000.0)
    amplitude_spectrum = smooth_spectrum_by_frequency(amplitude_spectrum, frequency_axis, float(smoothing_hz))
    return build_zero_phase_wavelet_from_amplitude_spectrum(
        amplitude_spectrum,
        fft_size,
        int(wavelet_sample_total),
    )


def build_convolution_design_matrix(
    reflectivity_series: np.ndarray,
    wavelet_sample_total: int,
) -> np.ndarray:
    reflectivity = np.asarray(reflectivity_series, dtype=np.float64).reshape(-1)
    sample_count = max(int(wavelet_sample_total), 1)
    center_index = sample_count // 2
    padded = np.pad(
        reflectivity,
        (center_index, sample_count - center_index - 1),
        mode="constant",
        constant_values=0.0,
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, sample_count)
    return np.asarray(windows[:, ::-1], dtype=np.float64)


def estimate_wavelet_spectrum(
    wavelet: np.ndarray,
    sample_interval_ms: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    dt_seconds = max(float(sample_interval_ms), 0.25) / 1000.0
    wavelet_array = normalized_trace(np.asarray(wavelet, dtype=np.float64))
    if wavelet_array.size == 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64), 0.0

    spectrum = np.abs(np.fft.rfft(wavelet_array))
    frequency_axis = np.fft.rfftfreq(wavelet_array.size, d=dt_seconds)
    max_amplitude = float(np.max(spectrum)) if spectrum.size else 0.0
    if max_amplitude > 1.0e-9:
        spectrum = spectrum / max_amplitude

    dominant_frequency_hz = 0.0
    if spectrum.size > 1:
        dominant_index = 1 + int(np.argmax(spectrum[1:]))
        dominant_frequency_hz = float(frequency_axis[dominant_index])

    return (
        np.asarray(frequency_axis, dtype=np.float64),
        np.asarray(spectrum, dtype=np.float64),
        float(dominant_frequency_hz),
    )
```

- [ ] **Step 4: Run the wavelet-service unit tests and confirm they pass**

Run:

```powershell
python -m unittest tests.domain.test_well_tie_wavelet_service -v
```

Expected: `OK` with 5 passing tests

- [ ] **Step 5: Commit the extracted wavelet math cluster**

```powershell
git add domain/well_tie_wavelet_service.py tests/domain/test_well_tie_wavelet_service.py
git commit -m "feat: extract pure wavelet math helpers"
```

### Task 4: Rewire `main.py` to consume the wavelet service

**Files:**
- Create: `tests/test_main_wavelet_aliases.py`
- Modify: `main.py:227-234`
- Modify: `main.py:7257-7275`
- Modify: `main.py:8069-8229`

- [ ] **Step 1: Write the failing alias test for `main.py` wavelet helpers**

```python
# tests/test_main_wavelet_aliases.py
from __future__ import annotations

import unittest

import main
from domain.well_tie_wavelet_service import (
    build_convolution_design_matrix,
    build_zero_phase_wavelet_from_amplitude_spectrum,
    estimate_wavelet_spectrum,
    estimate_zero_phase_wavelet_from_autocorrelation,
    normalized_trace,
    pearson_trace_correlation,
    smooth_spectrum_by_frequency,
    wavelet_sample_count,
)


class MainWaveletAliasTests(unittest.TestCase):
    def test_main_aliases_wavelet_helpers(self) -> None:
        self.assertIs(main._normalized_trace, normalized_trace)
        self.assertIs(main._pearson_trace_correlation, pearson_trace_correlation)
        self.assertIs(main._wavelet_sample_count, wavelet_sample_count)
        self.assertIs(main._smooth_spectrum_by_frequency, smooth_spectrum_by_frequency)
        self.assertIs(main._build_zero_phase_wavelet_from_amplitude_spectrum, build_zero_phase_wavelet_from_amplitude_spectrum)
        self.assertIs(main._estimate_zero_phase_wavelet_from_autocorrelation, estimate_zero_phase_wavelet_from_autocorrelation)
        self.assertIs(main._build_convolution_design_matrix, build_convolution_design_matrix)
        self.assertIs(main._estimate_wavelet_spectrum, estimate_wavelet_spectrum)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the alias test to prove `main.py` still owns the wavelet helper bodies**

Run:

```powershell
python -m unittest tests.test_main_wavelet_aliases.MainWaveletAliasTests.test_main_aliases_wavelet_helpers -v
```

Expected: `FAIL` with an `AssertionError` showing `main._normalized_trace` is not `domain.well_tie_wavelet_service.normalized_trace`

- [ ] **Step 3: Import the extracted wavelet helpers into `main.py` and delete the duplicate bodies**

```python
# main.py (wavelet import block and alias block only)
try:
    from domain.well_tie_wavelet_service import (
        build_convolution_design_matrix as _wavelet_build_convolution_design_matrix,
        build_zero_phase_wavelet_from_amplitude_spectrum as _wavelet_build_zero_phase_wavelet_from_amplitude_spectrum,
        estimate_wavelet_spectrum as _wavelet_estimate_wavelet_spectrum,
        estimate_zero_phase_wavelet_from_autocorrelation as _wavelet_estimate_zero_phase_wavelet_from_autocorrelation,
        normalized_trace as _wavelet_normalized_trace,
        pearson_trace_correlation as _wavelet_pearson_trace_correlation,
        smooth_spectrum_by_frequency as _wavelet_smooth_spectrum_by_frequency,
        wavelet_sample_count as _wavelet_service_sample_count,
    )
except ImportError:
    from .domain.well_tie_wavelet_service import (
        build_convolution_design_matrix as _wavelet_build_convolution_design_matrix,
        build_zero_phase_wavelet_from_amplitude_spectrum as _wavelet_build_zero_phase_wavelet_from_amplitude_spectrum,
        estimate_wavelet_spectrum as _wavelet_estimate_wavelet_spectrum,
        estimate_zero_phase_wavelet_from_autocorrelation as _wavelet_estimate_zero_phase_wavelet_from_autocorrelation,
        normalized_trace as _wavelet_normalized_trace,
        pearson_trace_correlation as _wavelet_pearson_trace_correlation,
        smooth_spectrum_by_frequency as _wavelet_smooth_spectrum_by_frequency,
        wavelet_sample_count as _wavelet_service_sample_count,
    )

_normalized_trace = _wavelet_normalized_trace
_pearson_trace_correlation = _wavelet_pearson_trace_correlation
_wavelet_sample_count = _wavelet_service_sample_count
_smooth_spectrum_by_frequency = _wavelet_smooth_spectrum_by_frequency
_build_zero_phase_wavelet_from_amplitude_spectrum = _wavelet_build_zero_phase_wavelet_from_amplitude_spectrum
_estimate_zero_phase_wavelet_from_autocorrelation = _wavelet_estimate_zero_phase_wavelet_from_autocorrelation
_build_convolution_design_matrix = _wavelet_build_convolution_design_matrix
_estimate_wavelet_spectrum = _wavelet_estimate_wavelet_spectrum
```

Delete the duplicated local helper definitions in these sections after the aliases are added:

- `main.py:7257-7275`
- `main.py:8069-8229`

- [ ] **Step 4: Run the wavelet routing verifications and compile check**

Run:

```powershell
python -m unittest tests.domain.test_well_tie_wavelet_service tests.test_main_wavelet_aliases -v
python -m py_compile main.py domain/well_tie_wavelet_service.py tests/test_main_wavelet_aliases.py
```

Expected: all tests pass and `py_compile` exits with code `0`

- [ ] **Step 5: Commit the `main.py` wavelet-service routing change**

```powershell
git add main.py tests/test_main_wavelet_aliases.py
git commit -m "refactor: move wavelet math out of main"
```

## Final Verification

After Task 4 completes, run the whole phase-1 verification set before considering the branch ready for review:

```powershell
python -m unittest `
  tests.domain.test_shared_utils `
  tests.domain.test_well_tie_wavelet_service `
  tests.test_main_shared_helper_aliases `
  tests.test_main_wavelet_aliases `
  -v

python -m py_compile `
  main.py `
  domain/shared_utils.py `
  domain/storage_dataset_service.py `
  domain/seismic_slice_service.py `
  domain/well_tie_wavelet_service.py `
  tests/conftest.py `
  tests/domain/test_shared_utils.py `
  tests/domain/test_well_tie_wavelet_service.py `
  tests/test_main_shared_helper_aliases.py `
  tests/test_main_wavelet_aliases.py
```

Expected:

- `unittest` reports all tests passing
- `py_compile` exits successfully
- `main.py` no longer contains local implementations for the two chosen subdomains
- `domain/shared_utils.py` and `domain/well_tie_wavelet_service.py` are the only canonical homes for those helpers
