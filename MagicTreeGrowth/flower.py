"""Animated flowers for Magic Tree Growth."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Callable, Protocol

import cv2
import numpy as np


class BranchLike(Protocol):
    """Minimal branch interface needed by flowers."""

    angle: float

    def point_at(self, progress: float) -> tuple[float, float]:
        """Return a point on the branch."""

    def growth_at(self, progress: float) -> float:
        """Return the tree growth value when that point becomes available."""


@dataclass(slots=True)
class FlowerSettings:
    """Tunable flower animation settings."""

    count: int = 48
    bloom_speed: float = 4.8
    close_speed: float = 1.6
    wind_speed: float = 1.3
    wind_strength: float = 3.5
    min_tree_growth: float = 0.58
    palette: tuple[tuple[int, int, int], ...] = (
        (203, 92, 245),
        (226, 112, 143),
        (250, 196, 86),
        (158, 108, 255),
        (101, 185, 248),
    )
    center_color: tuple[int, int, int] = (37, 185, 242)


@dataclass(slots=True)
class Flower:
    """A single flower attached to a branch."""

    branch: BranchLike
    progress: float
    side_offset: float
    radius: int
    petal_count: int
    petal_color: tuple[int, int, int]
    center_color: tuple[int, int, int]
    appear_growth: float
    phase: float
    bloom: float = 0.0
    target_bloom: float = 0.0

    def update(
        self,
        delta_time: float,
        tree_growth: float,
        bloom_requested: bool,
        settings: FlowerSettings,
    ) -> None:
        """Open petals while the bloom gesture is active."""
        can_bloom = tree_growth >= self.appear_growth
        self.target_bloom = 1.0 if bloom_requested and can_bloom else 0.0
        speed = settings.bloom_speed if self.target_bloom > self.bloom else settings.close_speed
        blend = 1.0 - math.exp(-speed * max(0.0, delta_time))
        self.bloom += (self.target_bloom - self.bloom) * blend

    def draw(
        self,
        frame: np.ndarray,
        time_seconds: float,
        settings: FlowerSettings,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
        scale: float,
    ) -> None:
        """Draw the flower with animated petal opening and wind sway."""
        if self.bloom <= 0.01:
            return

        center = transform(self._center(time_seconds, settings))
        open_radius = self.radius * self._smooth(self.bloom) * scale
        petal_length = max(1, round(open_radius * 1.5))
        petal_width = max(1, round(open_radius * 0.58))

        for index in range(self.petal_count):
            angle = (math.tau / self.petal_count) * index + self.phase * 0.08
            distance = open_radius * 0.78
            petal_center = (
                round(center[0] + math.cos(angle) * distance),
                round(center[1] + math.sin(angle) * distance),
            )
            cv2.ellipse(
                frame,
                petal_center,
                (petal_length, petal_width),
                math.degrees(angle),
                0,
                360,
                self._fade_color(self.petal_color),
                -1,
                cv2.LINE_AA,
            )

        cv2.circle(
            frame,
            (round(center[0]), round(center[1])),
            max(1, round(open_radius * 0.42)),
            self.center_color,
            -1,
            cv2.LINE_AA,
        )

    def _center(
        self,
        time_seconds: float,
        settings: FlowerSettings,
    ) -> tuple[float, float]:
        x_base, y_base = self.branch.point_at(self.progress)
        wind = math.sin(time_seconds * settings.wind_speed + self.phase)
        sway = wind * settings.wind_strength * self.bloom
        x_pos = x_base + math.sin(self.branch.angle) * self.side_offset + sway
        y_pos = y_base + math.cos(self.branch.angle) * self.side_offset
        return x_pos, y_pos

    def _fade_color(self, color: tuple[int, int, int]) -> tuple[int, int, int]:
        strength = 0.35 + 0.65 * self.bloom
        return tuple(round(channel * strength) for channel in color)

    @staticmethod
    def _smooth(value: float) -> float:
        value = max(0.0, min(1.0, value))
        return value * value * (3.0 - 2.0 * value)


@dataclass(slots=True)
class FlowerGarden:
    """Collection that manages flower generation and bloom updates."""

    settings: FlowerSettings = field(default_factory=FlowerSettings)
    flowers: list[Flower] = field(default_factory=list)

    def generate(
        self,
        branches: list[BranchLike],
        rng: random.Random,
    ) -> None:
        """Place flowers on mature outer branches."""
        candidates = [
            branch for branch in branches
            if branch.growth_at(0.5) >= self.settings.min_tree_growth
        ]
        if not candidates:
            self.flowers = []
            return

        self.flowers = [
            self._create_flower(rng.choice(candidates), rng)
            for _ in range(self.settings.count)
        ]

    def update_from_bloom_state(
        self,
        delta_time: float,
        tree_growth: float,
        bloom_requested: bool,
    ) -> None:
        """Update all flowers from the bloom gesture state."""
        for flower in self.flowers:
            flower.update(
                delta_time,
                tree_growth,
                bloom_requested,
                self.settings,
            )

    def draw(
        self,
        frame: np.ndarray,
        time_seconds: float,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
        scale: float,
    ) -> None:
        """Draw all flowers."""
        for flower in self.flowers:
            flower.draw(frame, time_seconds, self.settings, transform, scale)

    def _create_flower(self, branch: BranchLike, rng: random.Random) -> Flower:
        progress = rng.uniform(0.35, 0.98)
        sign = -1.0 if rng.random() < 0.5 else 1.0
        appear = branch.growth_at(progress) + rng.uniform(0.02, 0.14)
        return Flower(
            branch=branch,
            progress=progress,
            side_offset=sign * rng.uniform(5.0, 16.0),
            radius=rng.randint(5, 9),
            petal_count=rng.randint(5, 8),
            petal_color=rng.choice(self.settings.palette),
            center_color=self.settings.center_color,
            appear_growth=min(1.0, appear),
            phase=rng.uniform(0.0, math.tau),
        )
