"""Webcam access layer for Magic Tree Growth."""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType

import cv2
import numpy as np

if __package__:
    from .config import APP_CONFIG
else:  # pragma: no cover - supports direct script execution.
    from config import APP_CONFIG


@dataclass(slots=True)
class CameraSettings:
    """Runtime settings used to initialize the webcam."""

    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 60
    mirror: bool = True
    backend: int | None = None


class Camera:
    """Small wrapper around OpenCV's VideoCapture.

    The class owns the camera resource, mirrors frames for a natural webcam
    interaction, and reports failures without raising exceptions in the main
    loop.
    """

    def __init__(self, settings: CameraSettings | None = None) -> None:
        self.settings = settings or CameraSettings(
            index=APP_CONFIG.camera_index,
            width=APP_CONFIG.frame_width,
            height=APP_CONFIG.frame_height,
            fps=APP_CONFIG.target_fps,
        )
        self._capture: cv2.VideoCapture | None = None
        self.last_error: str | None = None

    @property
    def is_opened(self) -> bool:
        """Return True when the underlying webcam is available."""
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> bool:
        """Open the webcam and apply the configured capture properties."""
        self.release()
        self.last_error = None

        if self.settings.backend is None:
            capture = cv2.VideoCapture(self.settings.index)
        else:
            capture = cv2.VideoCapture(
                self.settings.index,
                self.settings.backend,
            )

        if not capture.isOpened():
            self.last_error = (
                f"Could not open camera with index {self.settings.index}."
            )
            capture.release()
            return False

        self._capture = capture
        self._apply_capture_settings()
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read one frame from the webcam.

        Returns:
            A tuple of ``(success, frame)``. ``frame`` is ``None`` when the
            camera is unavailable or a frame could not be read.
        """
        if not self.is_opened and not self.open():
            return False, None

        if self._capture is None:
            self.last_error = "Camera capture is not initialized."
            return False, None

        success, frame = self._capture.read()
        if not success or frame is None:
            self.last_error = "Failed to read frame from camera."
            return False, None

        if self.settings.mirror:
            frame = cv2.flip(frame, 1)

        return True, frame

    def release(self) -> None:
        """Release the webcam resource if it is currently open."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _apply_capture_settings(self) -> None:
        """Apply width, height, and FPS preferences to the capture device."""
        if self._capture is None:
            return

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        self._capture.set(cv2.CAP_PROP_FPS, self.settings.fps)

    def __enter__(self) -> Camera:
        """Open the camera when used as a context manager."""
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the camera when leaving a context manager."""
        self.release()
