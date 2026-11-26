from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "yolov8n.pt"
CAMERA_INDEX = 0
CONFIDENCE = 0.50
MIRROR_CAMERA = True  # Press M to toggle mirror preview
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_NAME = "iVon | AI Vision"
