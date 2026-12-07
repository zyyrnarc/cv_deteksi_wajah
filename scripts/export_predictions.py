
import csv
from pathlib import Path
from ultralytics import YOLO

# Lokasi model YOLO26n terbaik
MODEL_PATH = "runs/exp_yolo26n_9ekspresi_train_8/weights/best.pt"

# Folder gambar yang akan diprediksi
IMAGE_PATH = "dataset/balanced_5pct/train/images"

# Lokasi penyimpanan CSV
OUTPUT_PATH = "output/yolo_output.csv"

def main():
    model = YOLO(MODEL_PATH)

    Path("output").mkdir(exist_ok=True)

    columns = [
        "image_name",
        "detected",
        "class_id",
        "emotion",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2"
    ]

    total_images = 0
    total_detections = 0

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        results = model.predict(
            source=IMAGE_PATH,
            conf=0.25,
            save=False,
            stream=True,
            verbose=False
        )

        for result in results:
            total_images += 1
            image_name = Path(result.path).name

            if result.boxes is None or len(result.boxes) == 0:
                writer.writerow({
                    "image_name": image_name,
                    "detected": False
                })
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                emotion = model.names[class_id]
                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                writer.writerow({
                    "image_name": image_name,
                    "detected": True,
                    "class_id": class_id,
                    "emotion": emotion,
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })

                total_detections += 1

            if total_images % 100 == 0:
                print(f"Memproses {total_images} gambar...")

    print("\n=== SELESAI ===")
    print(f"Total gambar: {total_images}")
    print(f"Total deteksi wajah: {total_detections}")
    print(f"File CSV tersimpan di: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
