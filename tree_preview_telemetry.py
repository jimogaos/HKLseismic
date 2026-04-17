from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, TextIO

_TRUE_VALUES = {"1", "true", "yes", "on"}


def tree_preview_debug_enabled(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return str(source.get("SEGY_VIEWER_TREE_PREVIEW_DEBUG", "")).strip().lower() in _TRUE_VALUES


def tree_preview_log_path(workspace_root: str | os.PathLike[str]) -> Path:
    return Path(workspace_root) / "perf_logs" / "tree_preview_perf.jsonl"


def build_tree_preview_event(event: str, **fields: Any) -> dict[str, Any]:
    payload = {
        "event": str(event or "tree_preview"),
        "timestamp": fields.pop(
            "timestamp",
            datetime.now().astimezone().isoformat(timespec="milliseconds"),
        ),
    }
    payload.update(fields)
    return payload


def format_tree_preview_console_line(payload: Mapping[str, Any]) -> str:
    ordered_keys = (
        "event",
        "dataset_type",
        "dataset_id",
        "dataset_name",
        "request_token",
        "hit_source",
        "selection_to_first_paint_ms",
        "cache_lookup_ms",
        "snapshot_load_ms",
        "worker_build_ms",
        "render_ms",
        "property_panel_ms",
        "cache_size",
        "cache_limit",
        "evicted",
        "elapsed_ms_before_cancel",
        "elapsed_ms_before_error",
        "reason",
        "message",
    )
    parts = [f"{key}={payload[key]}" for key in ordered_keys if key in payload]
    return "[tree-preview] " + " ".join(parts)


@dataclass
class TreePreviewTrace:
    dataset_type: str
    dataset_id: int
    dataset_name: str
    request_token: int
    started_at: float
    hit_source: str = "rebuild"
    cache_lookup_ms: float = 0.0
    snapshot_load_ms: float = 0.0
    worker_build_ms: float = 0.0
    render_ms: float = 0.0
    property_panel_ms: float = 0.0
    cache_size: int = 0
    cache_limit: int = 0
    evicted: int = 0

    def complete_event(self, ended_at: float) -> dict[str, Any]:
        return build_tree_preview_event(
            "tree_preview",
            dataset_type=self.dataset_type,
            dataset_id=self.dataset_id,
            dataset_name=self.dataset_name,
            request_token=self.request_token,
            hit_source=self.hit_source,
            selection_to_first_paint_ms=max(0.0, (float(ended_at) - float(self.started_at)) * 1000.0),
            cache_lookup_ms=self.cache_lookup_ms,
            snapshot_load_ms=self.snapshot_load_ms,
            worker_build_ms=self.worker_build_ms,
            render_ms=self.render_ms,
            property_panel_ms=self.property_panel_ms,
            cache_size=self.cache_size,
            cache_limit=self.cache_limit,
            evicted=self.evicted,
        )

    def cancelled_event(self, ended_at: float, reason: str) -> dict[str, Any]:
        return build_tree_preview_event(
            "tree_preview_cancelled",
            dataset_type=self.dataset_type,
            dataset_id=self.dataset_id,
            dataset_name=self.dataset_name,
            request_token=self.request_token,
            reason=str(reason or "cancelled"),
            elapsed_ms_before_cancel=max(0.0, (float(ended_at) - float(self.started_at)) * 1000.0),
            cache_size=self.cache_size,
            cache_limit=self.cache_limit,
            evicted=self.evicted,
        )

    def error_event(self, ended_at: float, message: str) -> dict[str, Any]:
        return build_tree_preview_event(
            "tree_preview_error",
            dataset_type=self.dataset_type,
            dataset_id=self.dataset_id,
            dataset_name=self.dataset_name,
            request_token=self.request_token,
            message=str(message or "unknown error"),
            elapsed_ms_before_error=max(0.0, (float(ended_at) - float(self.started_at)) * 1000.0),
            cache_size=self.cache_size,
            cache_limit=self.cache_limit,
            evicted=self.evicted,
        )


class TreePreviewTelemetryWriter:
    def __init__(
        self,
        workspace_root: str | os.PathLike[str],
        enabled: bool,
        stream: TextIO | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root)
        self.enabled = bool(enabled)
        self.stream = sys.stderr if stream is None else stream

    def emit(self, payload: Mapping[str, Any]) -> None:
        if not self.enabled:
            return
        resolved_payload = dict(payload)
        resolved_payload.setdefault(
            "timestamp",
            datetime.now().astimezone().isoformat(timespec="milliseconds"),
        )
        try:
            print(format_tree_preview_console_line(resolved_payload), file=self.stream)
        except Exception:
            pass
        try:
            log_path = tree_preview_log_path(self.workspace_root)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(resolved_payload, ensure_ascii=False) + "\n")
        except Exception:
            pass
