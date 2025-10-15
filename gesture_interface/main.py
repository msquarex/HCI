from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np
import pyautogui

from .gesture_controller import GestureController
from .hand_detector import HandDetector


WINDOW_NAME = "Gesture-Controlled Virtual Interface"
FRAME_W = 640
FRAME_H = 480


def draw_text(frame, text: str, org: Tuple[int, int], color=(0, 255, 0), scale=0.7, thickness=2):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def main() -> None:
    screen_w, screen_h = pyautogui.size()
    controller = GestureController(screen_w, screen_h)
    detector = HandDetector(max_num_hands=1)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError("Webcam not accessible. Check camera permissions/device.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    prev_time = time.perf_counter()
    fps = 0.0
    action_text = ""

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))

            hands = detector.process(frame)

            # Draw and act on first hand
            if hands:
                detector.draw(frame, hands)
                hand = hands[0]
                cursor_xy, action = controller.perform_actions(hand, FRAME_W, FRAME_H)
                action_text = action
                # Visual marker at index tip
                ix, iy = hand.pixels[8]
                cv2.circle(frame, (ix, iy), 8, (0, 255, 255), 2)
            else:
                action_text = ""

            # FPS
            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

            # Overlays
            draw_text(frame, f"FPS: {fps:.1f}", (10, 24), (0, 255, 0))
            if action_text:
                draw_text(frame, action_text, (10, 50), (255, 255, 0))
            draw_text(frame, f"MP: {detector.last_process_ms:.1f} ms", (10, 76), (0, 200, 255))
            draw_text(frame, "q: quit", (10, FRAME_H - 10), (200, 200, 200), 0.6, 1)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


