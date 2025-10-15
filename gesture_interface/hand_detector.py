from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


# MediaPipe indices for hand landmarks for readability
THUMB_TIP = 4
THUMB_IP = 3
INDEX_TIP = 8
INDEX_PIP = 6
MIDDLE_TIP = 12
MIDDLE_PIP = 10
RING_TIP = 16
RING_PIP = 14
PINKY_TIP = 20
PINKY_PIP = 18
WRIST = 0
INDEX_MCP = 5


@dataclass
class HandLandmarks:
    """Container for a single hand's landmarks in both normalized and pixel coordinates."""
    normalized: List[Tuple[float, float]]
    pixels: List[Tuple[int, int]]
    handedness: str  # "Left" or "Right"
    visibility: float

    def distance_px(self, i: int, j: int) -> float:
        (x1, y1), (x2, y2) = self.pixels[i], self.pixels[j]
        return float(np.hypot(x2 - x1, y2 - y1))

    def hand_scale(self) -> float:
        """A scale reference based on index MCP to wrist distance in pixels."""
        return max(self.distance_px(INDEX_MCP, WRIST), 1.0)


class HandDetector:
    """
    Wrapper around MediaPipe Hands for efficient real-time inference.

    Responsibilities:
    - Initialize and own the MediaPipe Hands graph
    - Process BGR frames and output landmarks (normalized + pixel)
    - Provide utility methods: which fingers are up, distances, etc.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=1,
        )
        self._last_process_ms: float = 0.0

    def close(self) -> None:
        self._hands.close()

    def process(self, frame_bgr: np.ndarray) -> List[HandLandmarks]:
        """Run MediaPipe Hands and return a list of HandLandmarks.

        Args:
            frame_bgr: input frame in BGR color space (OpenCV default)
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        start = time.perf_counter()
        results = self._hands.process(frame_rgb)
        self._last_process_ms = (time.perf_counter() - start) * 1000.0

        output: List[HandLandmarks] = []
        if results.multi_hand_landmarks and results.multi_handedness:
            for lm, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
                normalized = [(p.x, p.y) for p in lm.landmark]
                pixels = [(int(p.x * w), int(p.y * h)) for p in lm.landmark]
                handedness = handed.classification[0].label
                visibility = float(np.mean([getattr(p, "visibility", 1.0) for p in lm.landmark]))
                output.append(HandLandmarks(normalized, pixels, handedness, visibility))
        return output

    def draw(self, frame_bgr: np.ndarray, hand_lms: List[HandLandmarks]) -> None:
        """Draw landmarks and connections using OpenCV primitives (no protobuf required)."""
        if not hand_lms:
            return
        # Prepare connections as index pairs
        connections = list(self._mp_hands.HAND_CONNECTIONS)
        for hand in hand_lms:
            pts = hand.pixels
            # Draw connections
            for a, b in connections:
                pa = pts[int(a)]
                pb = pts[int(b)]
                cv2.line(frame_bgr, pa, pb, (0, 255, 0), 2)
            # Draw keypoints
            for (x, y) in pts:
                cv2.circle(frame_bgr, (int(x), int(y)), 3, (0, 255, 255), -1)

    @staticmethod
    def fingers_up(hand: HandLandmarks) -> Tuple[bool, bool, bool, bool, bool]:
        """Return tuple (thumb, index, middle, ring, pinky) up state.

        For non-thumb fingers, compare PIP vs TIP y-position (y smaller means higher on image).
        For thumb, compare tip vs IP x-position with handedness consideration.
        """
        thumb, index, middle, ring, pinky = False, False, False, False, False

        # Non-thumb fingers: tip higher than PIP -> up
        index = hand.pixels[INDEX_TIP][1] < hand.pixels[INDEX_PIP][1]
        middle = hand.pixels[MIDDLE_TIP][1] < hand.pixels[MIDDLE_PIP][1]
        ring = hand.pixels[RING_TIP][1] < hand.pixels[RING_PIP][1]
        pinky = hand.pixels[PINKY_TIP][1] < hand.pixels[PINKY_PIP][1]

        # Thumb: Right hand -> tip.x > ip.x means up; Left hand flips
        if hand.handedness == "Right":
            thumb = hand.pixels[THUMB_TIP][0] > hand.pixels[THUMB_IP][0]
        else:
            thumb = hand.pixels[THUMB_TIP][0] < hand.pixels[THUMB_IP][0]

        return thumb, index, middle, ring, pinky

    @staticmethod
    def pinch_amount(hand: HandLandmarks) -> float:
        """Return normalized pinch distance (thumb-index) relative to hand scale."""
        raw = hand.distance_px(THUMB_TIP, INDEX_TIP)
        return raw / hand.hand_scale()

    @staticmethod
    def bbox(hand: HandLandmarks) -> Tuple[int, int, int, int]:
        xs = [x for x, _ in hand.pixels]
        ys = [y for _, y in hand.pixels]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        return x1, y1, x2, y2

    @property
    def last_process_ms(self) -> float:
        return self._last_process_ms


__all__ = [
    "HandDetector",
    "HandLandmarks",
    "THUMB_TIP",
    "INDEX_TIP",
    "MIDDLE_TIP",
]


