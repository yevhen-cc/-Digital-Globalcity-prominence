"""Install wordnet (+ optional omw-1.4) into this folder's nltk_data/."""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "nltk_data" / "corpora"
DEST.mkdir(parents=True, exist_ok=True)

PACKAGES = [
    (
        "wordnet.zip",
        [
            "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
            "https://ghproxy.net/https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
            "https://cdn.jsdelivr.net/gh/nltk/nltk_data@gh-pages/packages/corpora/wordnet.zip",
        ],
    ),
]


def download(urls: list[str], out: Path) -> None:
    last_err: Exception | None = None
    for url in urls:
        print(f"fetch {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(out, "wb") as fh:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    fh.write(chunk)
            if out.stat().st_size < 100_000:
                raise RuntimeError(f"file too small: {out.stat().st_size}")
            with zipfile.ZipFile(out, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(f"corrupt member: {bad}")
                zf.extractall(DEST)
            print(f"OK {out.name} bytes={out.stat().st_size}")
            return
        except Exception as exc:
            last_err = exc
            print(f"FAIL {url}: {exc}")
            if out.exists():
                out.unlink()
    raise SystemExit(f"全部镜像失败: {last_err}")


def main() -> None:
    for name, urls in PACKAGES:
        folder = DEST / name.replace(".zip", "")
        if folder.exists() and any(folder.iterdir()):
            print(f"skip existing {folder}")
            continue
        download(urls, DEST / name)

    import nltk
    from nltk.corpus import wordnet as wn

    nltk.data.path.insert(0, str(ROOT / "nltk_data"))
    print("wordnet ok", len(wn.synsets("happy")))


if __name__ == "__main__":
    main()
