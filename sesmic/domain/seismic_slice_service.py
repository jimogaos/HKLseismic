from __future__ import annotations


def _safe_float(value: object) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def _safe_int(value: object, default: int | None = None) -> int | None:
    try:
        return int(str(value).strip())
    except Exception:
        return default


def build_interval_count_sequence(
    start_ms: float,
    interval_ms: float,
    slice_count: int,
    *,
    max_count: int = 401,
) -> list[float]:
    count_value = int(_safe_int(slice_count, 0) or 0)
    if count_value <= 0:
        raise ValueError("slice_count must be greater than zero")
    if count_value > int(max_count):
        raise ValueError("slice_count is too large")

    start_value = float(_safe_float(start_ms) or 0.0)
    step_value = float(_safe_float(interval_ms) or 0.0)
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
