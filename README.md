# iVon | AI Vision
Webcam object detection and tracking with Python, OpenCV and YOLO.

## Setup (Windows / VS Code)
```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install -r requirements.txt
python main.py
```
The YOLOv8 nano model downloads automatically on first run (internet required).

## Controls
- Q or Esc: quit
- S: save screenshot to screenshots/
- M: toggle horizontal mirror preview
- H: hide/show analytics panel

## Features
- Live webcam detection and colored boxes per object class
- Confidence percentages
- Per-frame counts by class
- ByteTrack IDs and unique IDs seen during this run
- FPS, dashboard, screenshot saving

Edit config.py to change camera index, confidence threshold, resolution or default mirror mode.
Confidence is a model score, not a guarantee. Tracking IDs can change if an object is lost.
