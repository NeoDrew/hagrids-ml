"""Fetch the assessment video from Google Drive into data/input.mp4."""
from __future__ import annotations

import sys

import gdown

from . import config


def main() -> int:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if config.INPUT_VIDEO.exists() and config.INPUT_VIDEO.stat().st_size > 0:
        size = config.INPUT_VIDEO.stat().st_size
        print(f"Already exists: {config.INPUT_VIDEO} ({size:,} bytes)")
        return 0
    print(f"Downloading file id={config.GDRIVE_FILE_ID}\n      -> {config.INPUT_VIDEO}")
    out = gdown.download(id=config.GDRIVE_FILE_ID, output=str(config.INPUT_VIDEO), quiet=False)
    if not out:
        print(
            f"\ngdown failed. Manually open https://drive.google.com/file/d/{config.GDRIVE_FILE_ID}/view, "
            f"download the file, and save it as {config.INPUT_VIDEO}"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
