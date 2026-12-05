import os

# Mendapatkan direktori root proyek (cv/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
EMOJI_DIR = os.path.join(BASE_DIR, "emoji")

# Mapping class_id ke Label Bahasa Indonesia
LABELS_ID = {
    0: "Marah",
    1: "Sinis",
    2: "Jijik",
    3: "Takut",
    4: "Bahagia",
    5: "Netral",
    6: "Sedih",
    7: "Mengantuk",
    8: "Terkejut"
}

# Mapping class_id ke Emoji
EMOJIS = {
    0: "😠",
    1: "😒",
    2: "🤢",
    3: "😨",
    4: "😄",
    5: "😐",
    6: "😢",
    7: "😴",
    8: "😲"
}