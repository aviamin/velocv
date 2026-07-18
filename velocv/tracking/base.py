"""Tracker interface. Any implementation (SAM2 now, a mobile model later)
plugs into the pipeline through this contract."""
from __future__ import annotations

from typing import Callable, Protocol

import numpy as np


class Tracker(Protocol):
    def track(self, frames: list[np.ndarray], box: tuple[int, int, int, int],
              prompt_frame_idx: int,
              on_frame: Callable[[int, int], None] | None = None
              ) -> list[np.ndarray]:
        """One boolean mask (H, W) per frame; empty mask means lost."""
        ...


class FakeTracker:
    """Test double: returns pre-computed masks regardless of input."""

    def __init__(self, masks: list[np.ndarray]):
        self._masks = masks

    def track(self, frames, box, prompt_frame_idx, on_frame=None):
        return list(self._masks)
