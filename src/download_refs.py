"""Download per-character reference images. Idempotent."""
from __future__ import annotations

import sys
from urllib.parse import unquote, urlparse

import requests

from . import config

UA = "Mozilla/5.0 (compatible; HagridsML/0.1; +https://example.local)"


def _filename_for(url: str, idx: int) -> str:
    name = unquote(urlparse(url).path.rsplit("/", 1)[-1]) or f"img_{idx}.jpg"
    if len(name) > 80:
        ext = name.rsplit(".", 1)[-1] if "." in name else "jpg"
        name = f"img_{idx}.{ext}"
    return name


def fetch(url: str, dest: str) -> bool:
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=30, stream=True)
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if not ctype.startswith("image/"):
            print(f"  ! not image ({ctype}): {url}")
            return False
        with open(dest, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"  ! {e.__class__.__name__}: {url}")
        return False


def main() -> int:
    total_ok = 0
    for key, info in config.CHARACTERS.items():
        char_dir = config.REFS_DIR / key
        char_dir.mkdir(parents=True, exist_ok=True)
        existing = [p for p in char_dir.iterdir() if p.is_file()]
        print(f"\n[{info['display']}] -> {char_dir}  (existing: {len(existing)})")
        for idx, url in enumerate(info["refs"]):
            fn = _filename_for(url, idx)
            dest = char_dir / fn
            if dest.exists() and dest.stat().st_size > 0:
                print(f"  - cached: {fn}")
                total_ok += 1
                continue
            print(f"  + downloading: {fn}")
            if fetch(url, str(dest)):
                total_ok += 1
    print(f"\nTotal reference files available on disk: {total_ok}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
