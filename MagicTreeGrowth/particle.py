"""Lightweight particle effects for visual feedback."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import cv2
import numpy as np

if __package__:
    from .utils import clamp, to_int_point
else:  # pragma: no cover - supports direct script execution.
    from utils import clamp, to_int_point


Frame = np.ndarray


@dataclass(slots=True)
class Particle:
    """A short-lived colored point."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float
    color: tuple[int, int, int]
    life: float
    max_life: float

    def update(self, delta_time: float) -> bool:
        """Move the particle and return True while it remains alive."""
        self.life -= delta_time
        self.x += self.vx * delta_time
        self.y += self.vy * delta_time
        self.vy += 18.0 * delta_time
        return self.life > 0.0

    def draw(self, frame: Frame) -> None:
        """Draw the particle."""
        alpha = clamp(self.life / max(0.001, self.max_life), 0.0, 1.0)
        radius = max(1, round(self.radius * alpha))
        color = tuple(round(channel * alpha) for channel in self.color)
        cv2.circle(frame, to_int_point((self.x, self.y)), radius, color, -1, cv2.LINE_AA)


class ParticleSystem:
    """Owns sparkle particles used during bloom and reset feedback."""

    def __init__(self, seed: int = 84) -> None:
        self._rng = random.Random(seed)
        self._particles: list[Particle] = []

    def burst(
        self,
        center: tuple[float, float],
        count: int,
        palette: tuple[tuple[int, int, int], ...],
    ) -> None:
        """Spawn particles around a point."""
        for _ in range(count):
            angle = self._rng.uniform(0.0, math.tau)
            speed = self._rng.uniform(30.0, 115.0)
            life = self._rng.uniform(0.35, 0.85)
            self._particles.append(
                Particle(
                    x=center[0],
                    y=center[1],
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed - 20.0,
                    radius=self._rng.uniform(2.0, 5.0),
                    color=self._rng.choice(palette),
                    life=life,
                    max_life=life,
                )
            )

    def update(self, delta_time: float) -> None:
        """Advance all particles."""
        self._particles = [
            particle for particle in self._particles
            if particle.update(delta_time)
        ]

    def draw(self, frame: Frame) -> None:
        """Draw all particles."""
        for particle in self._particles:
            particle.draw(frame)
