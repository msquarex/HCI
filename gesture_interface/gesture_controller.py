from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pyautogui

from .hand_detector import (
    HandLandmarks,
    INDEX_TIP,
    MIDDLE_TIP,
    THUMB_TIP,
    RING_TIP,
    PINKY_TIP,
)


# Configure PyAutoGUI
pyautogui.FAILSAFE = True  # move mouse to top-left to abort


@dataclass
class SmoothingFilter:
    """Simple EMA-based smoothing for cursor coordinates."""
    alpha: float = 0.35
    _x: Optional[float] = None
    _y: Optional[float] = None

    def reset(self) -> None:
        self._x, self._y = None, None

    def update(self, x: float, y: float) -> Tuple[float, float]:
        if self._x is None or self._y is None:
            self._x, self._y = float(x), float(y)
        else:
            ax = self.alpha
            self._x = ax * float(x) + (1.0 - ax) * self._x
            self._y = ax * float(y) + (1.0 - ax) * self._y
        return self._x, self._y


class VolumeController:
    """Windows volume control using PyCAW."""

    def __init__(self) -> None:
        try:
            from comtypes import CLSCTX_ALL  # type: ignore
            from ctypes import POINTER, cast
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self._volume = cast(interface, POINTER(IAudioEndpointVolume))
            # Cache current scalar for incremental updates
            self._last_scalar = float(self._volume.GetMasterVolumeLevelScalar())
            self.available = True
        except Exception:
            self._volume = None
            self._last_scalar = 0.5
            self.available = False

    def set_scalar(self, v: float) -> None:
        if not self.available:
            return
        v = float(min(max(v, 0.0), 1.0))
        try:
            self._volume.SetMasterVolumeLevelScalar(v, None)
            self._last_scalar = v
        except Exception:
            # Ignore runtime errors from COM layer
            pass

    def nudge(self, delta: float) -> float:
        target = float(min(max(self._last_scalar + delta, 0.0), 1.0))
        self.set_scalar(target)
        return target

    def get(self) -> float:
        return float(self._last_scalar)


class GestureController:
    """Interprets hand state into OS actions with smoothing and debouncing."""

    def __init__(self, screen_w: int, screen_h: int) -> None:
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.smoother = SmoothingFilter(alpha=0.35)
        self.last_left_click_ms = 0.0
        self.last_right_click_ms = 0.0
        self.last_volume_update_ms = 0.0
        self.last_scroll_ms = 0.0
        self.volume_enabled: bool = False  # TEMP: volume disabled
        self.volume = VolumeController()
        self._last_index_y: Optional[int] = None
        self.action_text: str = ""

        # Tunable thresholds
        self.click_debounce_ms = 250.0
        self.scroll_debounce_ms = 15.0
        self.volume_debounce_ms = 40.0
        self.pinch_click_thresh = 0.45  # normalized distance for left click
        self.pinch_right_click_thresh = 0.38  # tighter with middle involved
        self.scroll_deadzone_px = 10
        self.scroll_gain = 4.0  # increase to scroll faster per movement

        # Volume knob state
        self._vol_mode_active: bool = False
        self._vol_anchor_angle: Optional[float] = None
        self._vol_last_step_time_ms: float = 0.0
        self._vol_step_deg: float = 6.0  # rotate by ~6 degrees per 2% volume
        self._vol_step_scalar: float = 0.02
        # Right click threshold for middle-thumb pinch
        self.middle_thumb_click_thresh = 0.42

    def _now(self) -> float:
        return time.perf_counter() * 1000.0

    def _within(self, ms_since: float, window_ms: float) -> bool:
        return (self._now() - ms_since) < window_ms

    def map_index_to_screen(self, index_xy: Tuple[int, int], frame_w: int, frame_h: int) -> Tuple[int, int]:
        ix, iy = index_xy
        x = np.interp(ix, (0, frame_w), (0, self.screen_w))
        y = np.interp(iy, (0, frame_h), (0, self.screen_h))
        sx, sy = self.smoother.update(x, y)
        # Clamp to screen
        sx = float(min(max(sx, 0.0), self.screen_w - 1))
        sy = float(min(max(sy, 0.0), self.screen_h - 1))
        return int(sx), int(sy)

    def _is_only_index_up(self, hand: HandLandmarks) -> bool:
        thumb_up, index_up, middle_up, ring_up, pinky_up = self._fingers_up(hand)
        return index_up and not (thumb_up or middle_up or ring_up or pinky_up)

    @staticmethod
    def _fingers_up(hand: HandLandmarks) -> Tuple[bool, bool, bool, bool, bool]:
        # Use detector's static method for consistent logic
        from .hand_detector import HandDetector

        return HandDetector.fingers_up(hand)

    def _pinch(self, hand: HandLandmarks) -> float:
        from .hand_detector import HandDetector

        return HandDetector.pinch_amount(hand)

    @staticmethod
    def _clustered_fingertips(hand: HandLandmarks, norm_thresh: float = 0.55) -> Tuple[bool, Tuple[float, float]]:
        """Return (is_clustered, centroid) for five fingertips cluster.

        Uses average distance of tips to their centroid normalized by hand scale.
        """
        tip_ids = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        pts = np.array([hand.pixels[i] for i in tip_ids], dtype=np.float32)
        cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
        dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        avg = float(np.mean(dists))
        norm = avg / hand.hand_scale()
        return (norm < norm_thresh), (cx, cy)

    @staticmethod
    def _angle_deg(origin: Tuple[float, float], pt: Tuple[float, float]) -> float:
        ang = float(np.degrees(np.arctan2(pt[1] - origin[1], pt[0] - origin[0])))
        # Map to [0, 360)
        if ang < 0:
            ang += 360.0
        return ang

    @staticmethod
    def _shortest_angular_delta_deg(a: float, b: float) -> float:
        """Return signed shortest delta from angle a to b (degrees)."""
        d = (b - a + 540.0) % 360.0 - 180.0
        return d

    def perform_actions(
        self,
        hand: HandLandmarks,
        frame_w: int,
        frame_h: int,
    ) -> Tuple[Optional[Tuple[int, int]], str]:
        """Return optional cursor position and action text executed this frame."""
        action = ""
        index_xy = hand.pixels[INDEX_TIP]
        middle_xy = hand.pixels[MIDDLE_TIP]
        thumb_up, index_up, middle_up, ring_up, pinky_up = self._fingers_up(hand)

        # Detect gestures
        now_ms = self._now()
        cursor_xy: Optional[Tuple[int, int]] = None

        if self._is_only_index_up(hand):
            # Cursor movement
            cursor_xy = self.map_index_to_screen(index_xy, frame_w, frame_h)
            pyautogui.moveTo(cursor_xy[0], cursor_xy[1], duration=0)
            action = "Move"

        # Left Click: index up and thumb close (pinch below threshold)
        pinch = self._pinch(hand)
        if index_up and pinch < self.pinch_click_thresh:
            if not self._within(self.last_left_click_ms, self.click_debounce_ms):
                pyautogui.click(button="left")
                self.last_left_click_ms = now_ms
                action = "Left Click"

        # Right Click: middle finger and thumb tips close together
        mt_norm = hand.distance_px(MIDDLE_TIP, THUMB_TIP) / hand.hand_scale()
        if middle_up and mt_norm < self.middle_thumb_click_thresh:
            if not self._within(self.last_right_click_ms, self.click_debounce_ms):
                pyautogui.click(button="right")
                self.last_right_click_ms = now_ms
                action = "Right Click"

        # Scroll: hand open (index+middle+ring+pinky up, thumb relaxed) and vertical motion
        open_hand = index_up and middle_up and ring_up and pinky_up
        if open_hand:
            if self._last_index_y is None:
                self._last_index_y = index_xy[1]
            dy = index_xy[1] - self._last_index_y
            if abs(dy) > self.scroll_deadzone_px and not self._within(self.last_scroll_ms, self.scroll_debounce_ms):
                base = max(1, abs(dy) // 4)
                steps = int(np.sign(dy) * max(1, int(base * self.scroll_gain)))
                pyautogui.scroll(-steps)
                self.last_scroll_ms = now_ms
                action = "Scroll"
            self._last_index_y = index_xy[1]
        else:
            self._last_index_y = index_xy[1]

        # Volume control: temporarily disabled
        if self.volume_enabled:
            clustered, centroid = self._clustered_fingertips(hand)
            if clustered:
                angle = self._angle_deg(centroid, index_xy)
                if not self._vol_mode_active:
                    self._vol_mode_active = True
                    self._vol_anchor_angle = angle
                else:
                    if self._vol_anchor_angle is not None:
                        delta_deg = self._shortest_angular_delta_deg(self._vol_anchor_angle, angle)
                        steps = int(delta_deg // self._vol_step_deg)
                        if steps != 0 and not self._within(self._vol_last_step_time_ms, self.volume_debounce_ms):
                            new_scalar = self.volume.nudge(steps * self._vol_step_scalar)
                            self._vol_last_step_time_ms = now_ms
                            action = f"Volume Knob: {int(new_scalar * 100)}%"
                            self._vol_anchor_angle = angle
            else:
                self._vol_mode_active = False
                self._vol_anchor_angle = None

        self.action_text = action
        return cursor_xy, action


__all__ = [
    "GestureController",
    "SmoothingFilter",
    "VolumeController",
]


