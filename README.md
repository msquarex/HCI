## Gesture-Controlled Virtual Interface

Control your Windows PC with hand gestures via webcam using Python, OpenCV, MediaPipe, PyAutoGUI, and PyCAW (volume).

### Requirements
- Windows 10/11
- Python 3.12
- Laptop/USB webcam

### Install
```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

If PyAutoGUI prompts for permissions or fails to control input, run your terminal as Administrator.

### Run
```bash
python -m gesture_interface.main
```

### Project Structure
- `gesture_interface/hand_detector.py`: MediaPipe Hands wrapper, landmarks utilities
- `gesture_interface/gesture_controller.py`: Gesture interpretation, smoothing, OS actions, volume
- `gesture_interface/main.py`: Video loop, overlays, orchestration

### Gestures
- Index finger only up: Move cursor
- Index + thumb close: Left click
- Middle + thumb close: Right click
- Open hand (all fingers up) + move up/down: Scroll
- Volume knob (temporarily disabled): Pinch all fingertips together, then rotate the hand to adjust volume

Notes:
- Cursor motion uses smoothing to reduce jitter.
- Clicks are debounced (~250 ms).
- Volume adjusts continuously with small rate limiting.

### Tips
- Ensure good lighting and hand fully visible.
- Keep hand roughly centered for best tracking.
- Press `q` in the window to exit.

### Troubleshooting
- Webcam not found: Close other apps using the camera, ensure driver works.
- Low FPS: Reduce other CPU-heavy apps; lighting helps MediaPipe tracking.
- No volume control: Ensure `pycaw` installed; some corporate policies block COM access.


