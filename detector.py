import cv2
import numpy as np
from ultralytics import YOLO
from config import MODEL_PATH, CONFIDENCE

class ObjectDetector:
    def __init__(self):
        self.model = YOLO(str(MODEL_PATH))
        self.seen_track_ids = set()

    @staticmethod
    def class_color(class_id):
        hue = (int(class_id) * 37 + 7) % 180
        hsv = np.uint8([[[hue, 220, 255]]])
        return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0])

    def detect(self, frame):
        results = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                                   conf=CONFIDENCE, verbose=False)
        result = results[0]
        output = frame.copy()
        counts, detections = {}, []

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            name = self.model.names[class_id]
            color = self.class_color(class_id)
            counts[name] = counts.get(name, 0) + 1

            track_id = int(box.id[0]) if box.id is not None else None
            if track_id is not None:
                self.seen_track_ids.add(track_id)

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = f"{name} {confidence * 100:.1f}%"
            if track_id is not None:
                label += f"  ID:{track_id}"

            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            top = max(0, y1 - th - baseline - 9)
            cv2.rectangle(output, (x1, top), (x1 + tw + 10, top + th + baseline + 8), color, -1)
            cv2.putText(output, label, (x1 + 5, top + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 15, 15), 2, cv2.LINE_AA)

            detections.append({"name": name, "confidence": round(confidence * 100, 2),
                               "track_id": track_id})

        return output, counts, detections, len(self.seen_track_ids)
