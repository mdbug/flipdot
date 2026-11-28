import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

Frame = np.ndarray
Renderer = Callable[["RenderContext"], Frame]


@dataclass
class RenderContext:
    """Inputs needed by mode renderers to produce a 1-bit frame."""

    frame: np.ndarray
    pose_results: Any
    face_mesh_results: Any
    estimated_distance: float | None
    mode_time: float
    panel_width: int
    panel_height: int
    input_hub: Any = None
    # 0..1 progress of the caricature exit hold (viewer backing away); None
    # outside an auto-caricature exit. Drives the shrink-back animation.
    caricature_exit_progress: float | None = None


class ModeRegistry:
    """Maps a mode key to a renderer callable."""

    # Minimum gap between logged tracebacks for one failing mode. A broken
    # renderer fails on every frame, so unthrottled logging would write
    # tracebacks at the frame rate.
    RENDER_ERROR_LOG_INTERVAL_SEC = 60.0

    def __init__(self) -> None:
        self._renderers: dict[str, Renderer] = {}
        self._last_render_error_log: dict[str, float] = {}

    def register(self, mode: str, renderer: Renderer) -> None:
        self._renderers[mode] = renderer

    def render(self, mode: str, context: RenderContext) -> Frame:
        """Render ``mode``, returning a blank frame if it is unknown or its renderer fails.

        A renderer exception must not escape into the main loop: it would end
        the process, and under systemd's ``Restart=always`` a bug that fails on
        every frame becomes a restart loop that reopens the camera, serial port
        and models every few seconds. One mode going dark is the smaller
        failure; the other modes and the menu keep working.
        """
        renderer = self._renderers.get(mode)
        if renderer is not None:
            try:
                return renderer(context)
            except Exception:
                self._log_render_error(mode)
        return np.zeros((context.panel_height, context.panel_width), dtype=np.uint8)

    def _log_render_error(self, mode: str) -> None:
        """Log the active exception for ``mode``, at most once per throttle interval."""
        now = time.monotonic()
        last = self._last_render_error_log.get(mode)
        if last is not None and now - last < self.RENDER_ERROR_LOG_INTERVAL_SEC:
            return
        self._last_render_error_log[mode] = now
        logger.exception(
            "Renderer for mode %r failed; showing a blank frame (repeats suppressed for %ss)",
            mode,
            int(self.RENDER_ERROR_LOG_INTERVAL_SEC),
        )
