
from pathlib import Path
import random
import shutil

# Lokasi proyek
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset asli
SOURCE = BASE_DIR / "dataset" / "9 Facial Expressions you need"

# Dataset baru yang seimbang
OUTPUT = BASE_DIR / "dataset" / "balanced_5pct"

# YAML baru
YAML_OUTPUT = BASE_DIR / "data" / "data_ekspresi_balanced.yaml"

# Pengaturan sampling
TARGET_PER_CLASS = 360
RANDOM_SEED = 42

CLASS_NAMES = {
    0: "Angry",
    1: "Contempt",
    2: "Disgust",
    3: "Fear",
    4: "Happy",
    5: "Natural",
    6: "Sad",
    7: "Sleepy",
    8: "Surprised",
}

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]

random.seed(RANDOM_SEED)


def find_image(stem, image_dir):
    for ext in IMAGE_EXTENSIONS:
        image_path = image_dir / (stem + ext)
        if image_path.exists():
            return image_path
    return None


def create_dataset():
    if OUTPUT.exists():
        print(f"Folder {OUTPUT} sudah ada.")
        print("Hentikan proses agar data sebelumnya tidak tertimpa.")
        return

    labels_dir = SOURCE / "train" / "labels"
    images_dir = SOURCE / "train" / "images"

    # Kelompokkan gambar berdasarkan kelas
    class_images = {i: [] for i in CLASS_NAMES}
    skipped = 0

    print("Memeriksa label dataset asli...")

    for label_path in labels_dir.glob("*.txt"):
        class_ids = set()

        try:
            with open(label_path, "r", encoding="utf-8") as file:
                for line in file:
                    parts = line.strip().split()

                    if parts:
                        class_ids.add(int(parts[0]))
        except (ValueError, OSError):
            skipped += 1
            continue

        # Lewati label kosong atau gambar dengan kelas berbeda
        if len(class_ids) != 1:
            skipped += 1
            continue

        class_id = next(iter(class_ids))

        if class_id not in CLASS_NAMES:
            skipped += 1
            continue

        image_path = find_image(label_path.stem, images_dir)

        if image_path is None:
            skipped += 1
            continue

        class_images[class_id].append(
            (image_path, label_path)
        )

    print("\nJumlah gambar yang tersedia:")

    for class_id, name in CLASS_NAMES.items():
        print(f"{name:12}: {len(class_images[class_id])}")

    # Pastikan semua kelas memiliki cukup gambar
    insufficient = [
        CLASS_NAMES[i]
        for i in CLASS_NAMES
        if len(class_images[i]) < TARGET_PER_CLASS
    ]

    if insufficient:
        print("\nSampling dibatalkan.")
        print("Gambar tidak mencukupi untuk:", insufficient)
        return

    # Siapkan folder dataset baru
    train_images = OUTPUT / "train" / "images"
    train_labels = OUTPUT / "train" / "labels"

    train_images.mkdir(parents=True)
    train_labels.mkdir(parents=True)

    print("\nMulai mengambil sampel seimbang...")

    total = 0

    for class_id, name in CLASS_NAMES.items():
        selected = random.sample(
            class_images[class_id],
            TARGET_PER_CLASS
        )

        for image_path, label_path in selected:
            new_stem = f"{class_id}_{image_path.stem}"

            shutil.copy2(
                image_path,
                train_images / f"{new_stem}{image_path.suffix}"
            )

            shutil.copy2(
                label_path,
                train_labels / f"{new_stem}.txt"
            )

        total += len(selected)
        print(f"{name:12}: {len(selected)} gambar")

    # YAML: training baru, validasi dan test tetap asli
    yaml_content = f"""path: '{BASE_DIR.as_posix()}'
train: dataset/balanced_5pct/train/images
val: dataset/9 Facial Expressions you need/valid/images
test: dataset/9 Facial Expressions you need/test/images
nc: 9
names:
  0: Angry
  1: Contempt
  2: Disgust
  3: Fear
  4: Happy
  5: Natural
  6: Sad
  7: Sleepy
  8: Surprised
"""

    YAML_OUTPUT.write_text(yaml_content, encoding="utf-8")

    print("\n================================")
    print("DATASET SELESAI DIBUAT")
    print("================================")
    print(f"Total gambar : {total}")
    print(f"Folder       : {OUTPUT}")
    print(f"YAML         : {YAML_OUTPUT}")
    print(f"Label dilewati: {skipped}")
    print("\nDataset asli tidak diubah.")


if __name__ == "__main__":
    create_dataset()
