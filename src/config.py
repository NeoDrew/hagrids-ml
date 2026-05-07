"""Paths, character map, reference URLs, recognition settings."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REFS_DIR = DATA_DIR / "references"
OUTPUT_DIR = ROOT / "output"
INPUT_VIDEO = DATA_DIR / "input.mp4"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npz"
OUTPUT_VIDEO = OUTPUT_DIR / "annotated.mp4"

GDRIVE_FILE_ID = "1CM1IWUN59ZWml9MwgrvSHXz_9AirIiuU"

DETECTOR_BACKEND = "retinaface"
EMBEDDING_MODEL = "Facenet512"
DISTANCE_METRIC = "cosine"
COSINE_THRESHOLD = 0.40
MARGIN = 0.05
FRAME_SKIP_K = 2

CHARACTERS: dict[str, dict] = {
    "harry": {
        "display": "Harry Potter",
        "refs": [
            "https://upload.wikimedia.org/wikipedia/commons/1/12/DanielRadcliffe.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/9/99/Daniel_Radcliffe_2009.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/6/62/Daniel_Radcliffe.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/7/70/Daniel_Radcliffe_2013.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/a/a2/Daniel_Radcliffe_%22Kill_Your_Darlings%22_Columbia_University_-_6902796746.jpg",
        ],
    },
    "ron": {
        "display": "Ron Weasley",
        "refs": [
            "https://upload.wikimedia.org/wikipedia/commons/a/ab/Rupert_Grint.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/c/c2/Rupert_Grint_on_March_31%2C_2012.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/2/27/Rupert_Grint_at_Berlin_Film_Festival_2026%2C_%28P1230675%29_%28cropped2%29.jpg",
        ],
    },
    "hermione": {
        "display": "Hermione Granger",
        "refs": [
            "https://upload.wikimedia.org/wikipedia/commons/7/77/Emma_Watson_GoF_Premiere_2.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/7/7f/Emma_Watson_2013.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/f/f8/Emma_Watson_2%2C_2013.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/3/31/Emma_Watson_2012_Shankbone.JPG",
            "https://upload.wikimedia.org/wikipedia/commons/5/5f/Emma_Watson_Uruguay_3.png",
        ],
    },
    "mcgonagall": {
        "display": "Prof. McGonagall",
        "refs": [
            "https://upload.wikimedia.org/wikipedia/commons/8/80/Dame_Maggie_Smith-cropped_%28cropped%29.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/2/28/Maggie_Smith_-_Vintage_%28trim%29.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/c/cb/Dame_Maggie_Smith_1973_%28front_side%29_%28cropped%29.jpg",
        ],
    },
    "snape": {
        "display": "Prof. Severus Snape",
        "refs": [
            "https://upload.wikimedia.org/wikipedia/commons/f/fc/Alan_Rickman_by_David_Shankbone_%28cropped%29.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/f/fe/Alan_Rickman_after_Seminar_%283%29.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/7/74/Alan_Rickman_after_Seminar_%281%29.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/9/98/AlanRickmanDec2009.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/7/74/Alan_Rickman_BAM_2011-01-11_n1.jpg",
        ],
    },
}

CHARACTER_KEYS = list(CHARACTERS.keys())
