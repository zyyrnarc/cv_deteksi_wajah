from ultralytics import YOLO
from .config import MODEL_PATH, LABELS_ID, EMOJIS

class ExpressionDetector:
    def __init__(self, model_path: str = MODEL_PATH):
        # Load model (pastikan file best.pt sudah ada di folder models/)
        self.model = YOLO(model_path)
        
    def predict(self, image_input):
        # image_input bisa berupa path string atau numpy array (dari OpenCV/FastAPI)
        results = self.model(image_input, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                detections.append({
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "confidence": round(conf, 4),
                    "class_id": cls,
                    "label": LABELS_ID.get(cls, "Tidak Diketahui"),
                    "emoji": EMOJIS.get(cls, "❓")
                })
                
        # Urutkan berdasarkan confidence tertinggi (descending)
        detections.sort(key=lambda x: x["confidence"], reverse=True)
        return detections