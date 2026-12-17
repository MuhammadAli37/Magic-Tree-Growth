from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Callable

import cv2
import numpy as np

if __package__:
    from .animation import SmoothValue
    from .flower import FlowerGarden
    from .particle import ParticleSystem
    from .utils import clamp, smoothstep
else:  # pragma: no cover - supports direct script execution.
    from animation import SmoothValue
    from flower import FlowerGarden
    from particle import ParticleSystem
    from utils import clamp, smoothstep


@dataclass(slots=True)
class TreeSettings:
    max_height: int = 420
    ground_level: float = 0.82
    seed_radius: int = 12
    trunk_thickness: int = 18
    max_depth: int = 6
    base_growth: float = 0.12
    stage_speed: float = 7.5
    branch_angle_degrees: float = 32.0
    branch_angle_jitter_degrees: float = 9.0
    length_decay: float = 0.68
    length_jitter: float = 0.12
    leaf_count: int = 360
    leaf_fade_span: float = 0.16
    wind_speed: float = 1.8
    wind_strength: float = 7.0
    seed: int = 42
    ground_color: tuple[int, int, int] = (55, 96, 53)
    seed_color: tuple[int, int, int] = (38, 70, 118)
    trunk_color: tuple[int, int, int] = (35, 62, 105)
    twig_color: tuple[int, int, int] = (48, 84, 132)


@dataclass(slots=True)
class Branch:
    start: tuple[float, float]
    length: float
    angle: float
    thickness: int
    depth: int
    start_growth: float
    end_growth: float
    children: list[Branch] = field(default_factory=list)

    @property
    def end(self) -> tuple[float, float]:
        return self.point_at(1.0)

    def point_at(self, progress: float) -> tuple[float, float]:
        progress = max(0.0, min(1.0, progress))
        distance = self.length * progress
        return (
            self.start[0] + math.cos(self.angle) * distance,
            self.start[1] - math.sin(self.angle) * distance,
        )

    def growth_at(self, progress: float) -> float:
        span = self.end_growth - self.start_growth
        return self.start_growth + span * max(0.0, min(1.0, progress))

    def draw(
        self,
        frame: np.ndarray,
        growth: float,
        settings: TreeSettings,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
        scale: float,
    ) -> None:
        local_growth = self._local_growth(growth)
        if local_growth <= 0.0:
            return

        color = self._color(settings)
        thickness = max(1, round(self.thickness * (0.65 + local_growth * 0.35) * scale))
        start = self._as_point(transform(self.start))
        end = self._as_point(transform(self.point_at(local_growth)))
        cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)

        for child in self.children:
            child.draw(frame, growth, settings, transform, scale)

    def _local_growth(self, growth: float) -> float:
        if growth <= self.start_growth:
            return 0.0
        if growth >= self.end_growth:
            return 1.0

        span = self.end_growth - self.start_growth
        return 1.0 if span <= 0.0 else (growth - self.start_growth) / span

    def _color(self, settings: TreeSettings) -> tuple[int, int, int]:
        factor = 0.0 if settings.max_depth <= 0 else self.depth / settings.max_depth
        return tuple(
            round(start + (end - start) * min(1.0, factor))
            for start, end in zip(settings.trunk_color, settings.twig_color)
        )

    @staticmethod
    def _as_point(point: tuple[float, float]) -> tuple[int, int]:
        return round(point[0]), round(point[1])


@dataclass(slots=True)
class Leaf:
    branch: Branch
    progress: float
    side_offset: float
    size: int
    color: tuple[int, int, int]
    appear_growth: float
    phase: float
    rotation: float
    sway_scale: float

    def draw(self, frame: np.ndarray, growth: float, time_seconds: float,
             settings: TreeSettings, transform: Callable[[tuple[float, float]], tuple[float, float]],
             scale: float) -> None:
        fade = self._fade(growth, settings.leaf_fade_span)
        if fade <= 0.0:
            return

        x_base, y_base = self.branch.point_at(self.progress)
        wind = math.sin(time_seconds * settings.wind_speed + self.phase)
        sway = wind * settings.wind_strength * self.sway_scale * fade
        x_pos = x_base + math.sin(self.branch.angle) * self.side_offset + sway
        y_pos = y_base + math.cos(self.branch.angle) * self.side_offset
        x_pos, y_pos = transform((x_pos, y_pos))
        axes = (max(1, round(self.size * fade * scale)),
                max(1, round(self.size * 0.52 * fade * scale)))
        angle = self.rotation - math.degrees(self.branch.angle)
        center = (round(x_pos), round(y_pos))
        color = tuple(round(channel * (0.35 + 0.65 * fade))
                      for channel in self.color)
        cv2.ellipse(frame, center, axes, angle, 0, 360,
                    color, -1, cv2.LINE_AA)

    def _fade(self, growth: float, span: float) -> float:
        value = (growth - self.appear_growth) / max(0.001, span)
        value = max(0.0, min(1.0, value))
        return value * value * (3.0 - 2.0 * value)


class Tree:
    """Procedural tree with independently animated growth stages."""

    def __init__(self, settings: TreeSettings | None = None) -> None:
        self.settings = settings or TreeSettings()
        self.trunk_growth = SmoothValue(self.settings.base_growth, self.settings.base_growth, self.settings.stage_speed)
        self.branch_growth = SmoothValue(0.0, 0.0, self.settings.stage_speed)
        self.leaf_growth = SmoothValue(0.0, 0.0, self.settings.stage_speed)
        self.flower_growth = SmoothValue(0.0, 0.0, self.settings.stage_speed)
        self.flowers = FlowerGarden()
        self.particles = ParticleSystem(self.settings.seed + 11)
        self._root: Branch | None = None
        self._leaves: list[Leaf] = []
        self._layout_size: tuple[int, int] | None = None
        self._layout_anchor: tuple[float, float] | None = None
        self._render_scale = 1.0
        self._time_seconds = 0.0

    @property
    def current_growth(self) -> float:
        """Return combined tree maturity for compatibility with flowers."""
        return clamp(
            self.trunk_growth.value * 0.38
            + self.branch_growth.value * 0.37
            + self.leaf_growth.value * 0.25,
            0.0,
            1.0,
        )

    def set_target_growth(self, growth: float) -> None:
        """Set every growth stage target from one combined maturity value."""
        growth = clamp(growth, 0.0, 1.0)
        self.trunk_growth.set_target(max(self.settings.base_growth, min(1.0, growth / 0.38)))
        self.branch_growth.set_target(clamp((growth - 0.28) / 0.42, 0.0, 1.0))
        self.leaf_growth.set_target(clamp((growth - 0.58) / 0.42, 0.0, 1.0))

    def grow(self, amount: float) -> None:
        self.set_target_growth(self.target_growth + max(0.0, amount))

    @property
    def target_growth(self) -> float:
        """Return combined target maturity."""
        return clamp(
            self.trunk_growth.target * 0.38
            + self.branch_growth.target * 0.37
            + self.leaf_growth.target * 0.25,
            0.0,
            1.0,
        )

    def grow_trunk(self, amount: float) -> None:
        """Request trunk growth."""
        self.trunk_growth.add_target(amount)

    def grow_branches(self, amount: float) -> None:
        """Request branch growth."""
        if self.trunk_growth.target >= 0.7:
            self.branch_growth.add_target(amount)

    def grow_leaves(self, amount: float) -> None:
        """Request leaf growth."""
        # Unlock leaf growth when either the visible branches or the queued
        # branch target has reached the mature stage.
        if max(self.branch_growth.value, self.branch_growth.target) >= 0.45:
            self.leaf_growth.add_target(amount)

    def bloom_flowers(self, amount: float) -> None:
        """Request flower blooming."""
        # Same idea for flowers: accept either visible leaf growth or the
        # queued target so blooming stays responsive during animation.
        if max(self.leaf_growth.value, self.leaf_growth.target) >= 0.35:
            previous_target = self.flower_growth.target
            self.flower_growth.add_target(amount)
            if previous_target < 0.05 <= self.flower_growth.target:
                self._burst_canopy()

    def grow_complete(self, amount: float) -> None:
        """Request all growth stages at once."""
        self.trunk_growth.add_target(amount)
        self.branch_growth.add_target(amount)
        self.leaf_growth.add_target(amount)
        self.flower_growth.add_target(amount)

    def set_branch_angles(self, angle_degrees: float | None = None,
                          jitter_degrees: float | None = None) -> None:
        if angle_degrees is not None:
            self.settings.branch_angle_degrees = max(5.0, angle_degrees)
        if jitter_degrees is not None:
            self.settings.branch_angle_jitter_degrees = max(0.0, jitter_degrees)
        self._root = None
        self._layout_size = None

    def update(self, delta_time: float) -> None:
        if delta_time <= 0.0:
            return

        self._time_seconds += delta_time
        self.trunk_growth.update(delta_time)
        self.branch_growth.update(delta_time)
        self.leaf_growth.update(delta_time)
        self.flower_growth.update(delta_time)
        self.flowers.update_from_bloom_state(
            delta_time,
            self.current_growth,
            self.flower_growth.value > 0.02,
        )
        self.particles.update(delta_time)

    def draw(self, frame: np.ndarray) -> None:
        self._ensure_layout(frame)
        self._draw_ground(frame)
        self._draw_seed(frame)
        print(f"Leaves: {len(self._leaves)}")
        print(f"Flowers: {len(self.flowers.flowers)}")

        if self._root is not None:
            self._root.draw(
                frame,
                self._branch_draw_growth(),
                self.settings,
                self._transform_point,
                self._render_scale,
            )

        for leaf in self._leaves:
            leaf.draw(
                frame,
                self._leaf_draw_growth(),
                self._time_seconds,
                self.settings,
                self._transform_point,
                self._render_scale,
            )

        self.flowers.draw(frame, self._time_seconds, self._transform_point, self._render_scale)
        self.particles.draw(frame)

    def reset(self) -> None:
        self.trunk_growth.snap(self.settings.base_growth)
        self.branch_growth.snap(0.0)
        self.leaf_growth.snap(0.0)
        self.flower_growth.snap(0.0)
        if self._layout_size is not None:
            width, height = self._layout_size
            self.particles.burst(
                (width * 0.5, height * self.settings.ground_level - 80),
                36,
                ((80, 180, 90), (80, 160, 220), (240, 220, 120)),
            )

    def _ensure_layout(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        layout_size = (width, height)
        if self._root is not None and self._layout_size == layout_size:
            return

        ground_y = self._ground_y(height)
        trunk_length = min(self.settings.max_height, ground_y - 40)
        base = (width * 0.5, ground_y - self.settings.seed_radius)
        self._root = Branch(
            base, max(60.0, float(trunk_length)), math.pi / 2.0,
            self.settings.trunk_thickness, 0, 0.02, 0.38,
        )
        rng = random.Random(self.settings.seed)
        self._build_children(self._root, rng)
        self._leaves = self._generate_leaves(rng)
        self.flowers.generate(self._leaf_branches(), rng)
        self._layout_anchor = self._root.start
        self._render_scale = self._compute_render_scale(frame.shape[1], frame.shape[0])
        self._layout_size = layout_size

    def _branch_draw_growth(self) -> float:
        trunk_part = self.trunk_growth.value * 0.38
        branch_part = self.branch_growth.value * 0.62
        return clamp(trunk_part + branch_part, 0.0, 1.0)

    def _leaf_draw_growth(self) -> float:
        if self.leaf_growth.value <= 0.001:
            return 0.0
        return clamp(0.52 + smoothstep(self.leaf_growth.value) * 0.48, 0.0, 1.0)

    def _burst_canopy(self) -> None:
        if self._layout_size is None:
            return
        width, height = self._layout_size
        self.particles.burst(
            (width * 0.5, height * 0.36),
            44,
            self.flowers.settings.palette,
        )

    def _build_children(self, parent: Branch, rng: random.Random) -> None:
        if parent.depth >= self.settings.max_depth:
            return

        child_count = 3 if parent.depth in (1, 2) and rng.random() > 0.55 else 2
        spread = math.radians(self.settings.branch_angle_degrees)
        jitter = math.radians(self.settings.branch_angle_jitter_degrees)
        directions = (-1.0, 0.0, 1.0) if child_count == 3 else (-1.0, 1.0)
        for direction in directions:
            angle = parent.angle + spread * direction + rng.uniform(-jitter, jitter)
            child = self._create_child(parent, self._clamp_upward_angle(angle), rng)
            parent.children.append(child)
            self._build_children(child, rng)

    def _create_child(self, parent: Branch, angle: float,
                      rng: random.Random) -> Branch:
        length_scale = self.settings.length_decay + rng.uniform(
            -self.settings.length_jitter,
            self.settings.length_jitter,
        )
        start_growth = max(parent.start_growth, parent.end_growth - 0.03)
        span = max(0.06, (1.0 - parent.end_growth) * 0.36)
        end_growth = min(1.0, start_growth + span)
        return Branch(
            parent.end,
            max(14.0, parent.length * length_scale),
            angle,
            max(1, round(parent.thickness * 0.66)),
            parent.depth + 1,
            start_growth,
            end_growth,
        )

    def _generate_leaves(self, rng: random.Random) -> list[Leaf]:
        branches = self._leaf_branches()
        if not branches:
            return []

        weights = [branch.length * (1.0 + branch.depth * 0.35) for branch in branches]
        leaves: list[Leaf] = []
        for _ in range(self.settings.leaf_count):
            branch = rng.choices(branches, weights=weights, k=1)[0]
            progress = rng.uniform(0.18, 0.96)
            sign = -1.0 if rng.random() < 0.5 else 1.0
            appear = branch.growth_at(progress) + rng.uniform(0.03, 0.2)
            leaves.append(
                Leaf(
                    branch,
                    progress,
                    sign * rng.uniform(3.0, 12.0),
                    rng.randint(4, 8),
                    self._random_leaf_color(rng),
                    min(0.98, appear),
                    rng.uniform(0.0, math.tau),
                    rng.uniform(-35.0, 35.0),
                    rng.uniform(0.45, 1.25),
                )
            )
        return leaves

    def _leaf_branches(self) -> list[Branch]:
        if self._root is None:
            return []

        stack = [self._root]
        branches: list[Branch] = []
        while stack:
            branch = stack.pop()
            stack.extend(branch.children)
            if branch.depth >= 2:
                branches.append(branch)
        return branches

    def _draw_ground(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        cv2.rectangle(frame, (0, self._ground_y(height)), (width, height),
                      self.settings.ground_color, -1)

    def _draw_seed(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        center = (width // 2, self._ground_y(height) - self.settings.seed_radius)
        axes = (self.settings.seed_radius, self.settings.seed_radius + 4)
        cv2.ellipse(frame, center, axes, 0, 0, 360,
                    self.settings.seed_color, -1, cv2.LINE_AA)

    @staticmethod
    def _random_leaf_color(rng: random.Random) -> tuple[int, int, int]:
        return rng.randint(42, 88), rng.randint(118, 188), rng.randint(42, 96)

    def _ground_y(self, height: int) -> int:
        return int(height * self.settings.ground_level)

    @staticmethod
    def _clamp_upward_angle(angle: float) -> float:
        return max(math.radians(18.0), min(math.radians(162.0), angle))

    def _compute_render_scale(self, width: int, height: int) -> float:
        if self._layout_anchor is None or self._root is None:
            return 1.0

        anchor_x, anchor_y = self._layout_anchor
        min_dx = 0.0
        max_dx = 0.0
        min_dy = 0.0
        max_dy = 0.0
        stack = [self._root]
        while stack:
            branch = stack.pop()
            stack.extend(branch.children)
            for point in (branch.start, branch.end):
                dx = point[0] - anchor_x
                dy = point[1] - anchor_y
                min_dx = min(min_dx, dx)
                max_dx = max(max_dx, dx)
                min_dy = min(min_dy, dy)
                max_dy = max(max_dy, dy)

        for leaf in self._leaves:
            dx, dy = self._leaf_center(leaf)  # current wind-free center
            min_dx = min(min_dx, dx - anchor_x)
            max_dx = max(max_dx, dx - anchor_x)
            min_dy = min(min_dy, dy - anchor_y)
            max_dy = max(max_dy, dy - anchor_y)

        for flower in self.flowers.flowers:
            dx, dy = self._flower_center(flower)
            min_dx = min(min_dx, dx - anchor_x)
            max_dx = max(max_dx, dx - anchor_x)
            min_dy = min(min_dy, dy - anchor_y)
            max_dy = max(max_dy, dy - anchor_y)

        left_margin = 24.0
        right_margin = 24.0
        top_margin = 20.0
        bottom_margin = 28.0
        candidates: list[float] = []
        if min_dx < 0.0:
            candidates.append((anchor_x - left_margin) / -min_dx)
        if max_dx > 0.0:
            candidates.append((width - right_margin - anchor_x) / max_dx)
        if min_dy < 0.0:
            candidates.append((anchor_y - top_margin) / -min_dy)
        if max_dy > 0.0:
            candidates.append((height - bottom_margin - anchor_y) / max_dy)

        scale = min([1.0, *[candidate for candidate in candidates if candidate > 0.0]])
        return clamp(scale, 0.08, 1.0)

    def _transform_point(self, point: tuple[float, float]) -> tuple[float, float]:
        if self._layout_anchor is None:
            return point
        anchor_x, anchor_y = self._layout_anchor
        return (
            anchor_x + (point[0] - anchor_x) * self._render_scale,
            anchor_y + (point[1] - anchor_y) * self._render_scale,
        )

    def _leaf_center(self, leaf: Leaf) -> tuple[float, float]:
        x_base, y_base = leaf.branch.point_at(leaf.progress)
        x_pos = x_base + math.sin(leaf.branch.angle) * leaf.side_offset
        y_pos = y_base + math.cos(leaf.branch.angle) * leaf.side_offset
        return x_pos, y_pos

    def _flower_center(self, flower) -> tuple[float, float]:
        x_base, y_base = flower.branch.point_at(flower.progress)
        x_pos = x_base + math.sin(flower.branch.angle) * flower.side_offset
        y_pos = y_base + math.cos(flower.branch.angle) * flower.side_offset
        return x_pos, y_pos
