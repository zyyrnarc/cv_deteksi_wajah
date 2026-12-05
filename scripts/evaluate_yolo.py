
from ultralytics import YOLO
from pathlib import Path
import pandas as pd

# Lokasi utama proyek
BASE_DIR = Path(__file__).resolve().parent.parent

# Lokasi file
MODEL_PATH = BASE_DIR / "models" / "best_train_8.pt"
YAML_PATH = BASE_DIR / "data" / "data_ekspresi.yaml"
RUNS_DIR = BASE_DIR / "runs"


def evaluate_model():

    # Periksa file model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    # Periksa konfigurasi dataset
    if not YAML_PATH.exists():
        raise FileNotFoundError(
            f"File YAML tidak ditemukan: {YAML_PATH}"
        )

    print("Memuat model YOLO26n...")
    model = YOLO(str(MODEL_PATH))

    print("\nMemulai pengujian menggunakan dataset TEST...")

    metrics = model.val(
        data=str(YAML_PATH),
        split="test",
        imgsz=256,
        batch=2,
        device="cpu",
        workers=0,
        plots=True,
        project=str(RUNS_DIR),
        name="test_yolo26n",
        exist_ok=True
    )

    # Ambil hasil evaluasi
    results = metrics.results_dict

    # Simpan hasil ke CSV
    rows = []

    for metric_name, value in results.items():
        rows.append({
            "metric": metric_name,
            "value": float(value)
        })

    result_df = pd.DataFrame(rows)

    output_dir = Path(metrics.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "test_metrics.csv"
    result_df.to_csv(csv_path, index=False)

    print("\n===== HASIL PENGUJIAN MODEL =====")

    for metric_name, value in results.items():
        print(f"{metric_name}: {value}")

    print("\nPengujian selesai!")
    print(f"Hasil CSV: {csv_path}")
    print(f"Hasil grafik: {output_dir}")


if __name__ == "__main__":
    evaluate_model()
