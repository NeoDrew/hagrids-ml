"""Crop reference faces from the input video itself.

The Wikipedia photos are adult-era; the clip features 11-year-old actors. For each
(frame_idx, character, hint) tuple we run RetinaFace, pick one face by the hint, and
save the crop into data/references/<key>/ alongside the Wikipedia images.
"""
from __future__ import annotations

import sys

import cv2

from . import config, recognition

# (frame_index, character_key, face_hint). Hints: "largest", "leftmost", "rightmost", "center".
PICKS: list[tuple[int, str, str]] = [
    (1200, "harry",    "largest"),
    (1500, "harry",    "largest"),
    (2820, "harry",    "largest"),
    (3000, "harry",    "largest"),
    (960,  "hermione", "largest"),
    (1800, "hermione", "leftmost"),
    (300,  "hermione", "leftmost"),
    (2700, "ron",      "largest"),
    (480,  "snape",    "largest"),
    (600,  "snape",    "largest"),
    (720,  "snape",    "largest"),
    (2960, "mcgonagall", "largest"),
    (2930, "mcgonagall", "largest"),
    (2990, "mcgonagall", "largest"),
]


def _select(faces: list[dict], hint: str, frame_w: int) -> dict | None:
    if not faces:
        return None
    if hint == "largest":
        return max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
    if hint == "leftmost":
        return min(faces, key=lambda f: f["facial_area"]["x"] + f["facial_area"]["w"] / 2)
    if hint == "rightmost":
        return max(faces, key=lambda f: f["facial_area"]["x"] + f["facial_area"]["w"] / 2)
    if hint == "center":
        cx = frame_w / 2
        return min(faces, key=lambda f: abs((f["facial_area"]["x"] + f["facial_area"]["w"] / 2) - cx))
    raise ValueError(f"unknown hint: {hint}")


def main() -> int:
    if not config.INPUT_VIDEO.exists():
        print(f"ERROR: input video missing at {config.INPUT_VIDEO}. Run download_video first.")
        return 2

    print("Loading models...")
    recognition.load_models()

    cap = cv2.VideoCapture(str(config.INPUT_VIDEO))
    if not cap.isOpened():
        print(f"ERROR: cannot open {config.INPUT_VIDEO}")
        return 2
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    saved = 0
    for frame_idx, key, hint in PICKS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            print(f"  ! could not read frame {frame_idx}")
            continue
        faces = recognition.detect_faces(frame)
        chosen = _select(faces, hint, frame_w)
        if chosen is None:
            print(f"  ! frame {frame_idx} ({key}, {hint}): no face matched")
            continue
        fa = chosen["facial_area"]
        x, y, w, h = fa["x"], fa["y"], fa["w"], fa["h"]
        pad_x = int(w * 0.15); pad_y = int(h * 0.20)
        x0 = max(0, x - pad_x); y0 = max(0, y - pad_y)
        x1 = min(frame.shape[1], x + w + pad_x); y1 = min(frame.shape[0], y + h + pad_y)
        crop = frame[y0:y1, x0:x1]

        out_dir = config.REFS_DIR / key
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"video_f{frame_idx:04d}.jpg"
        cv2.imwrite(str(out_path), crop)
        print(f"  + {key}: frame {frame_idx} ({hint}) -> {out_path.name}  bbox {w}x{h}")
        saved += 1

    cap.release()
    print(f"\nSaved {saved} video-bootstrapped reference crops")
    return 0


if __name__ == "__main__":
    sys.exit(main())
