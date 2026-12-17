"""Application entry point for Magic Tree Growth."""

from __future__ import annotations

import argparse
import logging
import time

import cv2
import numpy as np

if __package__:
    from .animation import FrameTimer
    from .camera import Camera
    from .config import APP_CONFIG, AppConfig
    from .hand_tracker import HandInfo, HandTracker
    from .renderer import Renderer
    from .tree import Tree
else:  # pragma: no cover - supports direct script execution.
    from animation import FrameTimer
    from camera import Camera
    from config import APP_CONFIG, AppConfig
    from hand_tracker import HandInfo, HandTracker
    from renderer import Renderer
    from tree import Tree


Frame = np.ndarray

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)


class GestureController:
    """Maps hand gestures to tree growth commands."""

    def __init__(self, config: AppConfig = APP_CONFIG) -> None:
        self.config = config
        self._fist_hold_seconds = 0.0

    def apply(
        self,
        hands: dict[str, HandInfo],
        tree: Tree,
        delta_time: float,
    ) -> str:
        """Apply current gestures to the tree and return a status label."""
        left = hands.get("Left")
        right = hands.get("Right")
        left_open = bool(left and left.open)
        right_open = bool(right and right.open)
        left_fist = bool(left and left.fist)
        right_fist = bool(right and right.fist)

        if left_fist and right_fist:
            self._fist_hold_seconds += delta_time
            if self._fist_hold_seconds >= self.config.reset_hold_seconds:
                tree.reset()
                self._fist_hold_seconds = 0.0
                return "reset"
            return "hold fists"

        self._fist_hold_seconds = 0.0

        if left_open and right_open:
            tree.grow_complete(self.config.complete_growth_per_second * delta_time)
            return "complete tree"

        if left and left.pinch:
            tree.grow_leaves(self.config.leaf_growth_per_second * delta_time)
            return "grow leaves"

        if left_open:
            tree.bloom_flowers(self.config.flower_growth_per_second * delta_time)
            return "bloom flowers"

        if right and right.pinch:
            tree.grow_trunk(self.config.trunk_growth_per_second * delta_time)
            return "grow trunk"

        if right_open:
            tree.grow_branches(self.config.branch_growth_per_second * delta_time)
            return "grow branches"

        return "idle"


class MagicTreeApplication:
    """Owns the camera, tracking, animation, and OpenCV display loop."""

    def __init__(
        self,
        camera: Camera | None = None,
        tracker: HandTracker | None = None,
        tree: Tree | None = None,
        renderer: Renderer | None = None,
        config: AppConfig = APP_CONFIG,
        display: bool = True,
    ) -> None:
        self.config = config
        self.camera = camera or Camera()
        self.tracker = tracker or HandTracker(
            max_num_hands=config.max_hands,
            pinch_threshold=config.pinch_threshold,
            fist_fold_threshold=config.fist_fold_threshold,
        )
        self.tree = tree or Tree()
        self.renderer = renderer or Renderer()
        self.gestures = GestureController(config)
        self.timer = FrameTimer()
        self.display = display
        self._last_camera_error: str | None = None

    def run(self, max_frames: int | None = None) -> int:
        """Run the application until ESC is pressed or max_frames is reached."""
        frame_count = 0
        try:
            if self.display:
                cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)

            if not self.camera.open():
                self._log_camera_error()

            while max_frames is None or frame_count < max_frames:
                loop_started = time.perf_counter()
                delta_time = self.timer.tick()
                frame = self._read_frame()
                hands = self._track_hands(frame)
                gesture = self.gestures.apply(hands, self.tree, delta_time)

                self.tree.update(delta_time)
                self.tree.draw(frame)
                self.renderer.draw_status(frame, hands, self.timer.fps, gesture)

                frame_count += 1
                if self.display:
                    cv2.imshow(self.config.window_name, frame)
                    if cv2.waitKey(1) & 0xFF == self.config.quit_key:
                        return 0

                self._pace_frame(loop_started)

            return 0
        except cv2.error as error:
            LOGGER.error("OpenCV error: %s", error)
            return 1
        except Exception as error:  # noqa: BLE001 - keep the app exit graceful.
            LOGGER.error("Unexpected error: %s", error)
            return 1
        finally:
            self.tracker.close()
            self.camera.release()
            if self.display:
                cv2.destroyAllWindows()

    def _track_hands(self, frame: Frame) -> dict[str, HandInfo]:
        """Detect hands and draw landmarks on the frame."""
        return self.tracker.find_by_label(frame, draw=True)

    def _read_frame(self) -> Frame:
        """Read a webcam frame or return an error frame."""
        success, frame = self.camera.read()
        if success and frame is not None:
            self._last_camera_error = None
            return frame

        self._log_camera_error()
        return self._error_frame()

    def _error_frame(self) -> Frame:
        frame = np.full(
            (self.config.frame_height, self.config.frame_width, 3),
            24,
            dtype=np.uint8,
        )
        message = self.camera.last_error or "Camera unavailable."
        self.renderer.draw_camera_error(frame, message)
        return frame

    def _log_camera_error(self) -> None:
        message = self.camera.last_error or "Unable to read from the camera."
        if message != self._last_camera_error:
            LOGGER.warning(message)
            self._last_camera_error = message

    def _pace_frame(self, loop_started: float) -> None:
        target_seconds = 1.0 / max(1, self.config.target_fps)
        elapsed = time.perf_counter() - loop_started
        remaining = target_seconds - elapsed
        if remaining > 0.0:
            time.sleep(remaining)


class SyntheticCamera:
    """Camera-compatible source used for deterministic smoke tests."""

    last_error: str | None = None

    def open(self) -> bool:
        """Pretend to open a camera."""
        return True

    def read(self) -> tuple[bool, Frame]:
        """Return a synthetic mirrored-camera frame."""
        frame = np.full(
            (APP_CONFIG.frame_height, APP_CONFIG.frame_width, 3),
            (28, 38, 42),
            dtype=np.uint8,
        )
        cv2.putText(
            frame,
            "Synthetic camera",
            (40, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (210, 230, 220),
            2,
            cv2.LINE_AA,
        )
        return True, frame

    def release(self) -> None:
        """Release synthetic resources."""
        return None


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Gesture-controlled procedural tree.")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Run for a bounded number of frames, useful for smoke tests.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV windows for headless smoke tests.",
    )
    parser.add_argument(
        "--synthetic-camera",
        action="store_true",
        help="Use a generated frame source instead of a physical webcam.",
    )
    return parser.parse_args()


def main() -> int:
    """Initialize and run the Magic Tree Growth application."""
    args = parse_args()
    camera = SyntheticCamera() if args.synthetic_camera else None
    app = MagicTreeApplication(camera=camera, display=not args.no_display)
    return app.run(max_frames=args.max_frames)


if __name__ == "__main__":
    raise SystemExit(main())
