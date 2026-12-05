
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "9 Facial Expressions you need"

classes = {
    0: "Angry",
    1: "Contempt",
    2: "Disgust",
    3: "Fear",
    4: "Happy",
    5: "Natural",
    6: "Sad",
    7: "Sleepy",
    8: "Surprised"
}

for split in ["train", "valid", "test"]:
    label_dir = DATASET_DIR / split / "labels"
    counts = Counter()

    print(f"\nMemeriksa {split}...")

    for file in label_dir.glob("*.txt"):
        with file.open("r") as f:
            for line in f:
                parts = line.split()
                if parts:
                    counts[int(parts[0])] += 1

    print(f"\nHasil {split.upper()}:")
    for class_id, name in classes.items():
        print(f"{name:12}: {counts[class_id]}")
