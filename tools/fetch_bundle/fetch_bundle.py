"""Download the Appendix C validation bundle (SAM 3D Body / MHR).

The paper's second body model, SAM 3D Body, runs in a real-time C++/TensorRT
engine that is not part of this open release (Meta SAM license, separate
distribution). So Appendix C cannot be reproduced from raw video here the way
the GEM-X path can. Instead we ship the *rotation-matrix bundle* it produced:
three parquet files (index / rotations / gt_angles) that `movalytics validate`
reads directly. That is the reproducible unit for Appendix C.

The bundle (~385 MB) is a GitHub release asset rather than a committed file, so
`git clone` stays small. This script fetches it into a local directory.

CLI:  python tools/fetch_bundle/fetch_bundle.py [--out DIR]

Then:
    movalytics loso     <DIR> --output loso_report.json
    movalytics validate <DIR> loso_report.json --matched-camera Cam1
reproduces the Appendix C SAM 3D Body / MHR numbers
(matched-15 MAE 4.66 / cMAE 3.46 / r 0.615).
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path


REPO = "Babon-Innovations-b-v/movalytics"
TAG = "appendix-c-bundle-v1"
FILES = ("index.parquet", "rotations.parquet", "gt_angles.parquet")
BASE = f"https://github.com/{REPO}/releases/download/{TAG}"


def _download(url: str, dest: Path) -> None:
    """Stream `url` to `dest`, printing coarse progress."""
    def hook(block_num: int, block_size: int, total: int) -> None:
        if total > 0:
            done = min(block_num * block_size, total)
            sys.stdout.write(f"\r  {dest.name}: {done / 1e6:6.1f} / {total / 1e6:.1f} MB")
            sys.stdout.flush()
    urllib.request.urlretrieve(url, dest, reporthook=hook)
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fetch_bundle")
    parser.add_argument("--out", type=Path, default=Path("appendix_c_bundle"),
                        help="destination directory (default: ./appendix_c_bundle).")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[fetch-bundle] {REPO} release {TAG} -> {args.out}")
    for fname in FILES:
        dest = args.out / fname
        if dest.exists():
            print(f"  {fname} already present, skipping")
            continue
        try:
            _download(f"{BASE}/{fname}", dest)
        except Exception as exc:  # noqa: BLE001
            print(f"\n  failed to download {fname}: {exc}", file=sys.stderr)
            print("  If the repository is still private, download the release "
                  "assets manually with `gh release download` instead.",
                  file=sys.stderr)
            return 1
    print(f"[fetch-bundle] done. Reproduce Appendix C with:\n"
          f"  movalytics loso     {args.out} --output loso_report.json\n"
          f"  movalytics validate {args.out} loso_report.json --matched-camera Cam1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
