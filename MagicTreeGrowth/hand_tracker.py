"""Hand tracking and pinch detection for Magic Tree Growth."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from types import TracebackType
from typing import Any, Sequence

import cv2
import mediapipe as mp
import numpy as np

if __package__:
    from .config import APP_CONFIG
    from .utils import normalized_distance
else:  # pragma: no cover - supports direct script execution.
    from config import APP_CONFIG
    from utils import normalized_distance


Frame = np.ndarray
LandmarkPoint = tuple[float, float, float]

THUMB_TIP = 4
INDEX_FINGER_TIP = 8
MIDDLE_FINGER_TIP = 12
RING_FINGER_TIP = 16
PINKY_TIP = 20
INDEX_FINGER_MCP = 5
MIDDLE_FINGER_MCP = 9
RING_FINGER_MCP = 13
PINKY_MCP = 17
WRIST = 0
MAX_HANDS = 2
DEFAULT_PINCH_THRESHOLD = APP_CONFIG.pinch_threshold


@dataclass(slots=True, frozen=True)
class HandInfo:
    """Information returned for one detected hand."""

    label: str
    landmarks: list[LandmarkPoint]
    pinch: bool
    open: bool
    fist: bool


class HandTracker:
    """Detect up to two hands and report pinch state."""

    def __init__(
        self,
        max_num_hands: int = MAX_HANDS,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        pinch_threshold: float = DEFAULT_PINCH_THRESHOLD,
        fist_fold_threshold: float = APP_CONFIG.fist_fold_threshold,
    ) -> None:
        if not 1 <= max_num_hands <= MAX_HANDS:
            raise ValueError("max_num_hands must be between 1 and 2.")

        self.pinch_threshold = pinch_threshold
        self.fist_fold_threshold = fist_fold_threshold
        self._mp_hands = mp.solutions.hands
        self._drawing_utils = mp.solutions.drawing_utils
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def find_hands(self, frame: Frame, draw: bool = True) -> list[HandInfo]:
        """Return detected hands with label, landmarks, and pinch state.

        Args:
            frame: OpenCV BGR image. Landmarks are drawn on this frame when
                ``draw`` is True.
            draw: Whether to draw MediaPipe hand landmarks and connections.

        Returns:
            A list of ``HandInfo`` values, one for each detected hand.
        """
        # MediaPipe expects RGB input, while OpenCV camera frames are BGR.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self._hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        if not results.multi_hand_landmarks:
            return []

        hands: list[HandInfo] = []
        handedness = results.multi_handedness or []

        for index, hand_landmarks in enumerate(results.multi_hand_landmarks):
            label = self._get_hand_label(handedness, index)
            landmarks = self._extract_landmarks(hand_landmarks)
            pinch = self._is_pinching(landmarks)
            open_hand = self._is_open(landmarks)
            fist = self._is_fist(landmarks)

            if draw:
                self._draw_landmarks(frame, hand_landmarks)

            hands.append(
                HandInfo(
                    label=label,
                    landmarks=landmarks,
                    pinch=pinch,
                    open=open_hand,
                    fist=fist,
                )
            )

        return hands

    def find_by_label(self, frame: Frame, draw: bool = True) -> dict[str, HandInfo]:
        """Return detected hands keyed by MediaPipe handedness label."""
        hands: dict[str, HandInfo] = {}
        for hand in self.find_hands(frame, draw):
            if hand.label in {"Left", "Right"}:
                hands[hand.label] = hand
        return hands

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

    def _draw_landmarks(self, frame: Frame, hand_landmarks: Any) -> None:
        """Draw landmarks and hand connections on the frame."""
        self._drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
        )

    @staticmethod
    def _get_hand_label(handedness: Sequence[Any], index: int) -> str:
        """Return MediaPipe's Left/Right label for a detected hand."""
        if index >= len(handedness):
            return "Unknown"

        classifications = handedness[index].classification
        if not classifications:
            return "Unknown"

        return str(classifications[0].label).strip().title()

    @staticmethod
    def _extract_landmarks(hand_landmarks: Any) -> list[LandmarkPoint]:
        """Convert MediaPipe landmarks into normalized x, y, z tuples."""
        return [
            (landmark.x, landmark.y, landmark.z)
            for landmark in hand_landmarks.landmark
        ]

    def _is_pinching(self, landmarks: Sequence[LandmarkPoint]) -> bool:
        """Return True when thumb tip and index finger tip are touching."""
        if len(landmarks) <= max(THUMB_TIP, INDEX_FINGER_TIP):
            return False

        thumb_x, thumb_y, _ = landmarks[THUMB_TIP]
        index_x, index_y, _ = landmarks[INDEX_FINGER_TIP]

        # Normalized 2D distance keeps the threshold independent of resolution.
        distance = hypot(thumb_x - index_x, thumb_y - index_y)
        return distance <= self.pinch_threshold

    def _is_open(self, landmarks: Sequence[LandmarkPoint]) -> bool:
        """Return True when the four fingers are extended."""
        if len(landmarks) <= PINKY_TIP:
            return False

        extended = [
            landmarks[INDEX_FINGER_TIP][1] < landmarks[INDEX_FINGER_MCP][1],
            landmarks[MIDDLE_FINGER_TIP][1] < landmarks[MIDDLE_FINGER_MCP][1],
            landmarks[RING_FINGER_TIP][1] < landmarks[RING_FINGER_MCP][1],
            landmarks[PINKY_TIP][1] < landmarks[PINKY_MCP][1],
        ]
        return sum(extended) >= 4 and not self._is_pinching(landmarks)

    def _is_fist(self, landmarks: Sequence[LandmarkPoint]) -> bool:
        """Return True when fingertips are folded near the palm."""
        if len(landmarks) <= PINKY_TIP:
            return False

        palm_center = landmarks[MIDDLE_FINGER_MCP]
        wrist_distance = normalized_distance(landmarks[WRIST], palm_center)
        fold_limit = max(self.fist_fold_threshold, wrist_distance * 0.95)
        tip_distances = [
            normalized_distance(landmarks[INDEX_FINGER_TIP], palm_center),
            normalized_distance(landmarks[MIDDLE_FINGER_TIP], palm_center),
            normalized_distance(landmarks[RING_FINGER_TIP], palm_center),
            normalized_distance(landmarks[PINKY_TIP], palm_center),
        ]
        return sum(distance <= fold_limit for distance in tip_distances) >= 3

    def __enter__(self) -> HandTracker:
        """Allow the tracker to be used as a context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release MediaPipe resources when leaving a context manager."""
        self.close()
