from __future__ import annotations

import os
from dataclasses import dataclass

import pyqtgraph as pg


@dataclass(frozen=True)
class RenderBackendPolicy:
    interactive_backend: str
    final_backend: str
    prefer_gpu: bool
    gpu_enabled: bool
    background: str
    foreground: str
    antialias: bool


def apply_pyqtgraph_render_policy(
    *,
    background: str = "w",
    foreground: str = "k",
    antialias: bool = False,
    prefer_gpu: bool = False,
) -> RenderBackendPolicy:
    requested_gpu = bool(prefer_gpu)
    disable_gpu = str(os.environ.get("SEGY_VIEWER_DISABLE_OPENGL", "")).strip().lower() in {"1", "true", "yes"}
    gpu_enabled = False

    pg.setConfigOptions(antialias=bool(antialias), background=background, foreground=foreground)
    try:
        pg.setConfigOptions(useOpenGL=bool(requested_gpu and not disable_gpu))
        gpu_enabled = bool(requested_gpu and not disable_gpu)
    except Exception:
        gpu_enabled = False

    return RenderBackendPolicy(
        interactive_backend="pyqtgraph",
        final_backend="matplotlib",
        prefer_gpu=requested_gpu,
        gpu_enabled=gpu_enabled,
        background=str(background),
        foreground=str(foreground),
        antialias=bool(antialias),
    )
