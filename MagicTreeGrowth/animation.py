"""Reusable animation primitives."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

if __package__:
    from .utils import clamp
else:  # pragma: no cover - supports direct script execution.
    from utils import clamp


@dataclass(slots=True)
class SmoothValue:
    """A scalar value that eases toward a target."""

    value: float = 0.0
    target: float = 0.0
    speed: float = 6.0

    def add_target(self, amount: float) -> None:
        """Increase the target value within 0..1."""
        self.set_target(self.target + amount)

    def set_target(self, target: float) -> None:
        """Set the target value within 0..1."""
        self.target = clamp(target, 0.0, 1.0)

    def snap(self, value: float) -> None:
        """Set current and target values immediately."""
        self.value = clamp(value, 0.0, 1.0)
        self.target = self.value

    def update(self, delta_time: float) -> None:
        """Advance the current value toward the target."""
        blend = 1.0 - math.exp(-self.speed * max(0.0, delta_time))
        self.value += (self.target - self.value) * blend


class FrameTimer:
    """Tracks frame delta time and smoothed FPS."""

    def __init__(self) -> None:
        self._last_tick = time.perf_counter()
        self.fps = 0.0

    def tick(self) -> float:
        """Return elapsed seconds since the previous tick."""
        current_tick = time.perf_counter()
        delta_time = max(0.0, current_tick - self._last_tick)
        self._last_tick = current_tick
        if delta_time > 0.0:
            instant_fps = 1.0 / delta_time
            self.fps = instant_fps if self.fps <= 0.0 else self.fps * 0.9 + instant_fps * 0.1
        return delta_time
