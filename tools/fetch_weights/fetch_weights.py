"""GEM-X model-weight downloader.

CLI: `python tools/fetch_weights/fetch_weights.py …`.

Pulls GEM-X weights from the upstream NVIDIA Hugging Face repo
(`nvidia/GEM-X`). We don't host. Public repo; no auth needed for the
weights themselves, but the NVIDIA Open Model License applies — read
it before redistributing.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_DIR = (
    Path(__file__).resolve().parents[2] / "lib" / "gemx" / "weights"
)

HF_REPO_ID = "nvidia/GEM-X"

# Files we pull by default. `gem_smpl.ckpt` is optional (SMPL output
# path); skip unless you need it.
DEFAULT_FILES = [
    "gem_soma.ckpt",
    "mhr_model.pt",
    "vitpose.pth",
    "sam3d_body.ckpt",
]

ALL_FILES = DEFAULT_FILES + ["gem_smpl.ckpt"]


def _ensure_huggingface_hub() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("Installing huggingface_hub ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "-q", "huggingface_hub"])


def _download(weights_dir: Path, files: list[str]) -> None:
    _ensure_huggingface_hub()
    from huggingface_hub import hf_hub_download
    weights_dir.mkdir(parents=True, exist_ok=True)
    for fname in files:
        target = weights_dir / fname
        if target.exists():
            print(f"  {fname:18s} already present, skipping")
            continue
        print(f"  {fname:18s} downloading from {HF_REPO_ID} …")
        path = hf_hub_download(repo_id=HF_REPO_ID, filename=fname,
                               local_dir=str(weights_dir))
        # hf_hub_download may put it in a subdir; normalise.
        path = Path(path)
        if path != target and path.exists():
            path.rename(target)
        print(f"  {fname:18s} ok")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fetch_weights")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_DIR,
                        help="destination (default: lib/gemx/weights/).")
    parser.add_argument("--include-smpl", action="store_true",
                        help="also fetch gem_smpl.ckpt (~5 GB; only "
                             "needed if you want SMPL output).")
    args = parser.parse_args(argv)
    files = ALL_FILES if args.include_smpl else DEFAULT_FILES
    print(f"[fetch-weights] target: {args.weights_dir}")
    print(f"[fetch-weights] source: huggingface.co/{HF_REPO_ID}")
    print(f"[fetch-weights] {len(files)} files "
          f"({'incl. SMPL' if args.include_smpl else 'SOMA variant only'})")
    _download(args.weights_dir, files)
    print("[fetch-weights] done")
    print()
    print("NVIDIA Open Model License governs use of these weights:")
    print("  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
