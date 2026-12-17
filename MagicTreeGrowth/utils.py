"""Small utility functions used across Magic Tree Growth."""

from __future__ import annotations

from math import hypot
from typing import TypeVar


Number = TypeVar("Number", int, float)


def clamp(value: Number, minimum: Number, maximum: Number) -> Number:
    """Clamp a numeric value to the inclusive range."""
    return max(minimum, min(maximum, value))


def smoothstep(value: float) -> float:
    """Return a smooth 0..1 interpolation curve."""
    value = clamp(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def normalized_distance(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> float:
    """Return 2D distance between normalized MediaPipe landmarks."""
    return hypot(first[0] - second[0], first[1] - second[1])


def to_int_point(point: tuple[float, float]) -> tuple[int, int]:
    """Convert a floating point coordinate pair to OpenCV integer point."""
    return round(point[0]), round(point[1])
