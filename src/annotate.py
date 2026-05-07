"""Read input video, detect+recognize faces, write annotated.mp4."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from . import config, recognition

COLOR_BY_KEY = {
    "harry":      (60, 90, 255),
    "ron":        (32, 165, 218),
    "hermione":   (180, 130, 70),
    "mcgonagall": (60, 180, 75),
    "snape":      (40, 40, 40),
}
DEFAULT_COLOR = (200, 200, 200)


def load_ref_db(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        print(f"ERROR: missing {path}. Run `python -m src.build_db` first.")
        sys.exit(2)
    arch = np.load(path)
    return {k: arch[k] for k in arch.files}


def draw(frame_bgr: np.ndarray, boxes: list[tuple[int, int, int, int, str | None]]) -> None:
    for x, y, w, h, key in boxes:
        color = COLOR_BY_KEY.get(key, DEFAULT_COLOR)
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
        if key is None:
            continue
        label = config.CHARACTERS[key]["display"]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        ty = max(y - 6, th + 6)
        cv2.rectangle(frame_bgr, (x, ty - th - 4), (x + tw + 6, ty + 4), color, -1)
        cv2.putText(frame_bgr, label, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def process_frame(frame_bgr: np.ndarray, ref_db: dict[str, np.ndarray], threshold: float, margin: float) -> list[tuple]:
    boxes: list[tuple] = []
    for f in recognition.detect_faces(frame_bgr):
        fa = f["facial_area"]
        emb = recognition.embed_face(f["face"])
        key: str | None = None
        if emb is not None:
            key, _dist = recognition.match(emb, ref_db, threshold=threshold, margin=margin)
        boxes.append((int(fa["x"]), int(fa["y"]), int(fa["w"]), int(fa["h"]), key))
    return boxes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(config.INPUT_VIDEO))
    ap.add_argument("--output", default=str(config.OUTPUT_VIDEO))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--frame-skip", type=int, default=config.FRAME_SKIP_K,
                    help="Run detection+recognition every K-th frame; reuse boxes between.")
    ap.add_argument("--threshold", type=float, default=config.COSINE_THRESHOLD)
    ap.add_argument("--margin", type=float, default=config.MARGIN,
                    help="Minimum gap between best and second-best character distance.")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        print(f"ERROR: missing input video: {in_path}")
        return 2

    print("Loading models...")
    recognition.load_models()
    ref_db = load_ref_db(config.EMBEDDINGS_FILE)
    print("Ref counts:", {k: int(v.shape[0]) for k, v in ref_db.items()})

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        print(f"ERROR: cv2 cannot open {in_path}")
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames is not None:
        total_frames = min(total_frames, args.max_frames)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        print("ERROR: cv2.VideoWriter failed to open. Try a different codec/extension.")
        return 2

    last_boxes: list[tuple] = []
    pbar = tqdm(total=total_frames, unit="frame", dynamic_ncols=True)
    t0 = time.time()
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames is not None and i >= args.max_frames):
                break
            if i % args.frame_skip == 0:
                last_boxes = process_frame(frame, ref_db, args.threshold, args.margin)
            draw(frame, last_boxes)
            writer.write(frame)
            i += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()
        writer.release()
    dt = time.time() - t0
    print(f"\nDone: {out_path}  ({i} frames in {dt:.1f}s, {i/max(dt, 1e-6):.1f} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
