"""Download the real product photos listed in tests/real/manifest.json (1000 px wide thumbnails).

Usage: .venv\Scripts\python.exe -m scripts.fetch_real_fixtures
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core import paths  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "virtual-tryon-tests/0.1 (fixture download)"}


def out_dir() -> Path:
    paths.init()
    d = paths.data_dir() / "real_fixtures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get(c: httpx.Client, url: str, **kw) -> httpx.Response:
    """GET with backoff: Wikimedia answers 429 to quick successive requests."""
    for attempt in range(6):
        r = c.get(url, **kw)
        if r.status_code != 429:
            r.raise_for_status()
            return r
        time.sleep(float(r.headers.get("retry-after", 2 ** attempt)))
    r.raise_for_status()
    return r


def main() -> None:
    items = json.loads((ROOT / "tests" / "real" / "manifest.json").read_text(encoding="utf-8"))["items"]
    d = out_dir()
    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=60) as c:
        for it in items:
            dest = d / f"{it['name']}.jpg"
            if dest.is_file():
                print("ok (cached)", dest.name)
                continue
            r = get(c, API, params={"action": "query", "format": "json", "titles": "File:" + it["file"],
                                    "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 1000})
            page = next(iter(r.json()["query"]["pages"].values()))
            url = page["imageinfo"][0]["thumburl"]
            img = get(c, url)
            dest.write_bytes(img.content)
            print("ok", dest.name, len(img.content) // 1024, "KB")


if __name__ == "__main__":
    main()
