import cv2
import sys
import os

# Tambahkan root directory ke path agar bisa import dari folder app/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.detector import ExpressionDetector

def run_webcam():
    detector = ExpressionDetector()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Tidak dapat mengakses webcam.")
        return
        
    print("Webcam aktif. Tekan 'q' untuk keluar.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip frame agar seperti cermin (opsional)
        frame = cv2.flip(frame, 1)
        
        results = detector.predict(frame)
        
        for det in results:
            x1, y1, x2, y2 = map(int, det["bbox"])
            label = det["label"]
            emoji = det["emoji"]
            conf = det["confidence"]
            
            # Gambar bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Tampilkan label, emoji, dan confidence
            text = f"{emoji} {label} {conf:.2f}"
            cv2.putText(frame, text, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
        cv2.imshow("Deteksi Ekspresi Wajah (YOLO26n)", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_webcam()