# hagrids-ml

![clip](clip.png)

Face detection + recognition pipeline.

It takes a Harry Potter video clip, detects every face in every frame, and labels faces
that match one of five reference characters: Harry Potter, Ron Weasley, Hermione
Granger, Prof. McGonagall, Prof. Severus Snape. Detection uses RetinaFace;
recognition uses Facenet512 with cosine distance, both via the
[DeepFace](https://github.com/serengil/deepface) library.

The annotated output is written to `output/annotated.mp4`.

## Prerequisites

- macOS or Linux
- [`uv`](https://docs.astral.sh/uv/) (`brew install uv` or `pipx install uv`)
- A Python 3.11 interpreter (uv will install one if missing)
- ~1 GB free disk for model weights, the video, and the output

## Setup

```bash
uv sync --python 3.11
```

Creates `.venv/` with pinned dependencies (`deepface`, `tf-keras`, `tensorflow`,
`opencv-python`, `gdown`, `tqdm`). The recognition module sets
`TF_USE_LEGACY_KERAS=1` at import time to keep DeepFace on the Keras 2 API.

## Run the full pipeline

Each step is independant. Re-running skips work already on disk.

```bash
# 1. Download the assessment video to data/input.mp4
uv run python -m src.download_video

# 2. Download reference images (Wikipedia stills) to data/references/<character>/
uv run python -m src.download_refs

# 3. Crop a few era-matched face references from the video itself
#    (the kids in the clip are 11-12; adult Wikipedia photos don't match
#    well at the recommended cosine threshold)
uv run python -m src.bootstrap_refs

# 4. Build the reference embedding database into data/embeddings.npz
uv run python -m src.build_db

# 5. Annotate the video into output/annotated.mp4
uv run python -m src.annotate
```

On Apple Silicon, the full annotation of the 100-second 1080p clip takes 30-60 minutes
with the default `--frame-skip 2`.

## Useful flags

`src.annotate` accepts:

- `--max-frames N`: process only the first N frames
- `--frame-skip K`: run detection and recognition every K-th frame, reuse boxes between.
  Default `2`. Lower (1) is more accurate per frame; higher (3, 4) is faster.

- `--threshold T`: cosine-distance cutoff. Default `0.40`. Lower means fewer matches
  but more confident; higher means more matches at risk of false positives. DeepFace's
  tuned default for Facenet512 is `0.30`; we loosen to `0.40` because the kids' faces
  in the clip differ enough from adult-era reference photos to need it.
- `--margin M`: minimum gap between the best and second-best character distance.
  Default `0.05`. Faces where the top two characters are within this gap stay
  unlabelled (the box is still drawn). Era-matched child faces cluster tightly enough
  in Facenet512 space that a near-tie is unreliable.
- `--input` / `--output`: override paths.

Example smoke test:

```bash
uv run python -m src.annotate --max-frames 200 --output output/smoke.mp4
```

## Adding your own reference images

Drop JPG/PNG files into `data/references/<character>/` (where `<character>` is one of
`harry`, `ron`, `hermione`, `mcgonagall`, `snape`) and re-run `python -m src.build_db`.
The build picks the largest detected face per reference image. Era-matched,
front-facing portraits work best.

## Notes

- Wide / crowd shots: faces below ~60px don't embed reliably with Facenet512, so
  background students stay correctly unlabelled (just boxed).
- Frame skipping can cause boxes to lag by 1 frame on hard cuts. Use `--frame-skip 1`
  for strict per-frame results.
- gdown quota: if Google rate-limits the public download, the script prints a
  manual-download URL. Save the file as `data/input.mp4` and re-run.