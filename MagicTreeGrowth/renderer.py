"""OpenCV rendering helpers for the application frame."""

from __future__ import annotations

import cv2
import numpy as np

if __package__:
    from .hand_tracker import HandInfo
else:  # pragma: no cover - supports direct script execution.
    from hand_tracker import HandInfo


Frame = np.ndarray


class Renderer:
    """Draws UI overlays without owning application state."""

    def draw_status(
        self,
        frame: Frame,
        hands: dict[str, HandInfo],
        fps: float,
        gesture: str,
    ) -> None:
        """Draw FPS and gesture state."""
        self._label(frame, f"FPS {fps:04.1f}", (18, 34), (220, 245, 220))
        self._label(frame, f"Gesture: {gesture}", (18, 70), (230, 230, 245))

        y_pos = 106
        for side in ("Left", "Right"):
            hand = hands.get(side)
            state = "none"
            if hand is not None:
                if hand.fist:
                    state = "fist"
                elif hand.pinch:
                    state = "pinch"
                elif hand.open:
                    state = "open"
                else:
                    state = "tracked"
            self._label(frame, f"{side}: {state}", (18, y_pos), (205, 235, 255))
            y_pos += 34

    def draw_camera_error(self, frame: Frame, message: str) -> None:
        """Draw a camera error message on a fallback frame."""
        self._label(frame, message, (60, frame.shape[0] // 2 - 15), (235, 235, 235), 0.85, 2)
        self._label(frame, "Press ESC to exit.", (60, frame.shape[0] // 2 + 35), (170, 210, 170), 0.75, 2)

    @staticmethod
    def _label(
        frame: Frame,
        text: str,
        origin: tuple[int, int],
        color: tuple[int, int, int],
        scale: float = 0.68,
        thickness: int = 2,
    ) -> None:
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (15, 15, 15),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
