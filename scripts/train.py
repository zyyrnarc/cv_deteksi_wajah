from ultralytics import YOLO
from pathlib import Path
import shutil

# Lokasi utama proyek
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset training seimbang
YAML_PATH = BASE_DIR / "data" / "data_ekspresi_balanced.yaml"

# Dataset asli untuk evaluasi TEST
ORIGINAL_YAML = BASE_DIR / "data" / "data_ekspresi.yaml"

# Lokasi penyimpanan hasil
RUNS_DIR = BASE_DIR / "runs"
MODELS_DIR = BASE_DIR / "models"


def train_model():

    if not YAML_PATH.exists():
        raise FileNotFoundError(f"YAML training tidak ditemukan: {YAML_PATH}")

    if not ORIGINAL_YAML.exists():
        raise FileNotFoundError(f"YAML asli tidak ditemukan: {ORIGINAL_YAML}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Membuat nama eksperimen baru
    run_index = 1

    while (
        (RUNS_DIR / f"exp_yolo26n_9ekspresi_train_{run_index}").exists()
        or (MODELS_DIR / f"best_train_{run_index}.pt").exists()
    ):
        run_index += 1

    run_name = f"exp_yolo26n_9ekspresi_train_{run_index}"

    # Memuat model pretrained
    print("Memuat model YOLO26n...")
    model = YOLO("yolo26n.pt")

    print("Memulai training YOLO26n...")

    model.train(
        data=str(YAML_PATH),
        epochs=20,
        fraction=1.0,
        imgsz=256,
        batch=2,
        workers=0,
        device="cpu",
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=False,
        patience=10,
        cache=False,
        plots=True,
        save=True,
        val=True
    )

    # Mengambil model terbaik
    best_model_path = RUNS_DIR / run_name / "weights" / "best.pt"

    if not best_model_path.exists():
        raise FileNotFoundError("Model best.pt tidak ditemukan!")

    # Menyalin model ke folder models
    destination = MODELS_DIR / f"best_train_{run_index}.pt"
    shutil.copy2(best_model_path, destination)

    print("\nTraining selesai!")
    print(f"Model terbaik: {destination}")

    # Evaluasi menggunakan TEST dataset asli
    print("\nMemulai evaluasi dataset TEST...")

    best_model = YOLO(str(destination))

    metrics = best_model.val(
        data=str(ORIGINAL_YAML),
        split="test",
        imgsz=256,
        batch=2,
        device="cpu",
        workers=0,
        project=str(RUNS_DIR),
        name=f"test_train_{run_index}",
        exist_ok=False
    )

    print("\nEvaluasi selesai!")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    train_model()
