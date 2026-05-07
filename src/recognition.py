"""DeepFace wrappers: model warm-up, face detect, embedding, cosine matching."""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import cv2
import numpy as np
from deepface import DeepFace

from . import config


def load_models() -> None:
    dummy = (np.random.rand(160, 160, 3) * 255).astype("uint8")
    DeepFace.represent(
        img_path=dummy,
        model_name=config.EMBEDDING_MODEL,
        detector_backend="skip",
        enforce_detection=False,
    )
    DeepFace.extract_faces(
        img_path=dummy,
        detector_backend=config.DETECTOR_BACKEND,
        enforce_detection=False,
        align=False,
    )


def detect_faces(frame_bgr: np.ndarray) -> list[dict]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    try:
        faces = DeepFace.extract_faces(
            img_path=rgb,
            detector_backend=config.DETECTOR_BACKEND,
            enforce_detection=False,
            align=True,
        )
    except Exception:
        return []
    # enforce_detection=False returns a full-frame face of confidence 0 when nothing detected.
    return [f for f in faces if f.get("confidence", 0.0) > 0.5]


def embed_face(face_array: np.ndarray) -> np.ndarray | None:
    if face_array.dtype != np.uint8:
        face_uint8 = (face_array * 255).clip(0, 255).astype("uint8")
    else:
        face_uint8 = face_array
    try:
        rep = DeepFace.represent(
            img_path=face_uint8,
            model_name=config.EMBEDDING_MODEL,
            detector_backend="skip",
            enforce_detection=False,
        )
    except Exception:
        return None
    if not rep:
        return None
    return np.asarray(rep[0]["embedding"], dtype="float32")


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = a if a.ndim > 1 else a[None, :]
    a_n = a2 / (np.linalg.norm(a2, axis=1, keepdims=True) + 1e-12)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return 1.0 - a_n @ b_n.T


def match(
    embedding: np.ndarray,
    ref_db: dict[str, np.ndarray],
    threshold: float = config.COSINE_THRESHOLD,
    margin: float = config.MARGIN,
) -> tuple[str | None, float]:
    per_char: list[tuple[str, float]] = []
    for key, embs in ref_db.items():
        if embs.size == 0:
            continue
        per_char.append((key, float(cosine_distance(embedding, embs).min())))
    if not per_char:
        return None, float("inf")
    per_char.sort(key=lambda kv: kv[1])
    best_key, best_dist = per_char[0]
    if best_dist > threshold:
        return None, best_dist
    if len(per_char) > 1 and per_char[1][1] - best_dist < margin:
        return None, best_dist
    return best_key, best_dist
