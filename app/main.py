from fastapi import FastAPI, UploadFile, File, HTTPException
import cv2
import numpy as np
from .detector import ExpressionDetector

app = FastAPI(title="API Deteksi Ekspresi Wajah YOLO26n")

# Inisialisasi detector sekali saat server startup
detector = ExpressionDetector()

@app.get("/health")
def health_check():
    return {"status": "healthy", "message": "Server API Deteksi Ekspresi berjalan"}

@app.post("/predict")
async def predict_expression(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar")
        
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=400, detail="Gagal memproses gambar")
        
    results = detector.predict(img)
    return {"detections": results}