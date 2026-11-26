import cv2
import time
from datetime import datetime
from pathlib import Path
from detector import ObjectDetector
from config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, WINDOW_NAME, MIRROR_CAMERA

PROJECT_DIR = Path(__file__).resolve().parent
SCREENSHOTS_DIR = PROJECT_DIR / "screenshots"

def draw_dashboard(frame, counts, total, unique, fps, show_panel):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 54), (20, 23, 32), -1)
    cv2.putText(frame, "iVon  |  AI VISION", (20, 36), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (80, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:.1f}", (w - 155, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (100, 255, 160), 2, cv2.LINE_AA)

    if show_panel:
        x0, y0, pw = 15, 68, 300
        ph = min(155 + len(counts) * 27, max(180, h - 75))
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.84, frame, 0.16, 0, frame)
        cv2.putText(frame, "LIVE ANALYTICS", (x0 + 15, y0 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Objects in frame: {total}", (x0 + 15, y0 + 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Unique tracked IDs: {unique}", (x0 + 15, y0 + 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 220, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (x0 + 15, y0 + 103), (x0 + pw - 15, y0 + 103),
                 (75, 85, 100), 1, cv2.LINE_AA)
        y = y0 + 130
        for name, count in sorted(counts.items()):
            if y > y0 + ph - 10:
                break
            cv2.putText(frame, f"{name}: {count}", (x0 + 15, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 255, 175), 1, cv2.LINE_AA)
            y += 25
    return frame

def main():
    SCREENSHOTS_DIR.mkdir(exist_ok=True)
    detector = ObjectDetector()
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    if not camera.isOpened():
        print("ERROR: Webcam unavailable. Try CAMERA_INDEX = 1 in config.py.")
        return

    print("iVon AI Vision started | Q/ESC: quit | S: screenshot | M: mirror | H: dashboard")
    mirror, show_panel = MIRROR_CAMERA, True
    previous_time = time.time()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("ERROR: Could not read webcam frame.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            output, counts, detections, unique = detector.detect(frame)
            now = time.time()
            fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now
            output = draw_dashboard(output, counts, len(detections), unique, fps, show_panel)
            cv2.imshow(WINDOW_NAME, output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                path = SCREENSHOTS_DIR / ("ivon_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg")
                cv2.imwrite(str(path), output)
                print(f"Screenshot saved: {path}")
            elif key == ord("m"):
                mirror = not mirror
                print(f"Mirror mode: {'ON' if mirror else 'OFF'}")
            elif key == ord("h"):
                show_panel = not show_panel
            elif key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("iVon AI Vision stopped.")

if __name__ == "__main__":
    main()
