"""Build {character: [N, 512] embeddings} from data/references/<key>/, save to embeddings.npz."""
from __future__ import annotations

import sys

import cv2
import numpy as np

from . import config, recognition

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _largest_face(faces: list[dict]) -> dict | None:
    if not faces:
        return None
    return max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])


def main() -> int:
    print("Loading models...")
    recognition.load_models()

    db: dict[str, np.ndarray] = {}
    for key, info in config.CHARACTERS.items():
        char_dir = config.REFS_DIR / key
        if not char_dir.exists():
            print(f"\n[{info['display']}] no directory at {char_dir}")
            db[key] = np.zeros((0, 512), dtype="float32")
            continue
        files = sorted(p for p in char_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        print(f"\n[{info['display']}] {len(files)} candidate file(s)")
        embs: list[np.ndarray] = []
        for p in files:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"  ! cannot read: {p.name}")
                continue
            faces = recognition.detect_faces(bgr)
            face = _largest_face(faces)
            if face is None:
                print(f"  ! no face: {p.name}")
                continue
            emb = recognition.embed_face(face["face"])
            if emb is None:
                print(f"  ! no embedding: {p.name}")
                continue
            embs.append(emb)
            print(f"  ok: {p.name}")
        db[key] = np.stack(embs).astype("float32") if embs else np.zeros((0, 512), dtype="float32")
        print(f"  -> {len(embs)} embedding(s)")

    if all(arr.size == 0 for arr in db.values()):
        print("\nERROR: no embeddings produced. Populate data/references/<key>/ with face images.")
        return 2

    config.EMBEDDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(config.EMBEDDINGS_FILE, **db)
    print(f"\nSaved {config.EMBEDDINGS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
