"""Central configuration for Magic Tree Growth."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Runtime settings shared by the application."""

    window_name: str = "Magic Tree Growth"
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 60
    max_hands: int = 2
    pinch_threshold: float = 0.055
    fist_fold_threshold: float = 0.045
    trunk_growth_per_second: float = 0.95
    branch_growth_per_second: float = 0.85
    leaf_growth_per_second: float = 0.9
    flower_growth_per_second: float = 1.0
    complete_growth_per_second: float = 1.3
    reset_hold_seconds: float = 0.35
    quit_key: int = 27


APP_CONFIG = AppConfig()
