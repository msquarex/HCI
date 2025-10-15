<!-- 4167a17b-eef8-42fe-b1db-d4ad67ebb5a7 3c3ad908-b4c7-49ad-8ca8-d2cd7345d36a -->
# Gesture-Controlled Virtual Interface — Implementation Plan

## Tech & Target

- Python 3.12, OpenCV (`opencv-python`), MediaPipe (`mediapipe`), PyAutoGUI (`pyautogui`), NumPy, PyCAW (`pycaw`) for Windows volume
- Webcam via OpenCV, 30+ FPS target with lightweight drawing and throttled actions

## Project Structure

- `gesture_interface/`
- `hand_detector.py`: MediaPipe Hands wrapper, returns normalized and pixel landmarks, handedness, utilities (distance, fingers up)
- `gesture_controller.py`: Gesture interpretation, smoothing, action triggers (mouse, click, scroll, volume)
- `main.py`: Video loop, pipeline orchestration, on-screen overlays and status
- `requirements.txt`
- `README.md`

## Core Features

1. Real-time detection

- Initialize `mp.solutions.hands.Hands` once with tuned params (e.g., `max_num_hands=1`, `min_detection_confidence=0.6`, `min_tracking_confidence=0.6`)
- Convert BGR->RGB, process, extract landmarks

2. Cursor mapping

- Map index tip (landmark 8) to screen coords via PyAutoGUI
- Apply boundary box and smoothing filter

3. Gestures & Actions

- Index up only: move cursor
- Index + thumb close: left click (debounced)
- Index + middle + thumb close: right click (debounced)
- Hand open + vertical motion: scroll up/down proportional to delta-y (with deadzone and rate limit)
- Pinch (thumb-index distance) in/out: adjust system volume via PyCAW, continuous with sensitivity clamp

4. Visual feedback

- Draw landmarks and connections, show current gesture/action text, optional bar for volume level

5. Smoothing

- Exponential moving average (EMA) for cursor (configurable alpha)
- Optional Kalman-like fallback kept simple to maintain 30+ FPS

6. Performance

- Resize frame to 640x480, mark frames `cv2.CAP_PROP_FPS` best-effort
- Avoid expensive operations in loop; cache screen size; throttle click/volume updates

## Key Design Details

- Finger state detection using y-order for fingers and x-distance for thumb
- Distances computed from pixel coordinates with normalization by hand size (index MCP to wrist) for robustness
- Debounce windows: clicks ~200–300 ms, scroll step rate ~50–100 Hz clamp, volume update every ~30–60 ms
- Safety: Constrain cursor to screen bounds, ignore low-confidence frames, escape key `q` to quit

## Dependencies

- `opencv-python`, `mediapipe`, `pyautogui`, `numpy`, `pycaw`, `comtypes` (for pycaw), `screeninfo` (optional alt; PyAutoGUI provides size)

## Windows Volume via PyCAW

- Initialize endpoint and `IAudioEndpointVolume` once
- Convert pinch delta to `SetMasterVolumeLevelScalar` with clamp [0.0, 1.0]

## README

- Setup steps for Windows + Python 3.12, venv creation, `pip install -r requirements.txt`, run `python -m gesture_interface.main`
- List gestures and troubleshooting (permissions, focus, FPS tips)

## Risk Mitigation

- Permission prompts for control; suggest running as administrator if keyboard/mouse blocked
- Handle webcam not found and clean shutdown

## Acceptance Criteria

- Smooth cursor motion with visible landmarks and on-screen status
- All gestures map to actions reliably with debouncing
- README explains install and usage clearly

### To-dos

- [ ] Create project folder and initial files: hand_detector.py, gesture_controller.py, main.py
- [ ] Implement MediaPipe wrapper for landmarks, fingers-up, distances
- [ ] Implement gesture logic, smoothing, PyAutoGUI actions, pycaw volume
- [ ] Integrate camera loop, draw overlays, FPS, quit handling
- [ ] Tune thresholds, debounce, smoothing for 30+ FPS
- [ ] Add requirements.txt with pinned dependencies for Python 3.12
- [ ] Create README with setup, usage, gestures, troubleshooting