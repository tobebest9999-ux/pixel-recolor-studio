"""Download the official frozen DINOv2-S/14 safetensors backbone with SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

from pixel_layers.click_model import BACKBONE_FILE, BACKBONE_SHA256

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "artifacts" / BACKBONE_FILE
HF_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
URLS = {
    "huggingface": f"https://huggingface.co/facebook/dinov2-small/resolve/{HF_REVISION}/model.safetensors",
    "mirror": f"https://hf-mirror.com/facebook/dinov2-small/resolve/{HF_REVISION}/model.safetensors",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_url(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "pixel-recolor-studio/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        received = 0
        with tmp.open("wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                received += len(chunk)
                if total > 0:
                    pct = received * 100.0 / total
                    print(f"\rDownloading {dest.name}: {received / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
                else:
                    print(f"\rDownloading {dest.name}: {received / 1e6:.1f} MB", end="", flush=True)
    print()
    digest = sha256_file(tmp)
    if digest != BACKBONE_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch: expected {BACKBONE_SHA256}, got {digest}")
    shutil.move(str(tmp), str(dest))


def main() -> int:
    parser = argparse.ArgumentParser(description="Download verified DINOv2-S/14 weights for Pixel Recolor Studio.")
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "mirror"),
        default="auto",
        help="Download source: auto (Hugging Face then hf-mirror), huggingface, or mirror.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if a verified file already exists.")
    args = parser.parse_args()

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.is_file() and not args.force:
        if sha256_file(TARGET) == BACKBONE_SHA256:
            print(f"[OK] Verified backbone already exists: {TARGET}")
            return 0
        print(f"[WARN] Existing file checksum mismatch, re-downloading: {TARGET}")

    order = ["huggingface", "mirror"] if args.source == "auto" else [args.source]
    last_error: Exception | None = None
    for name in order:
        url = URLS[name]
        print(f"[INFO] Fetching DINOv2-S/14 from {name}: {url}")
        try:
            download_url(url, TARGET)
            print(f"[OK] Saved and verified: {TARGET}")
            return 0
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc
            print(f"[WARN] Failed from {name}: {exc}")

    print(f"[ERROR] Unable to download DINOv2-S/14 backbone: {last_error}", file=sys.stderr)
    print("You can manually download facebook/dinov2-small model.safetensors to:", file=sys.stderr)
    print(f"  {TARGET}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
