"""End-to-end pipeline test.

For one fixed input video, asserts the full pipeline (GEM-X →
movalytics extract with the production `soma_gemx_v14` calibration)
produces clinical angles matching the checked-in expected CSVs to
within tolerance.

What it exercises:

  walking.mp4  ──run_gemx──▶ rotations.npz
                  │
                  └── movalytics extract ──▶ angles/*.csv
                                              │
                                              └── diff vs expected/

Hardware: CUDA GPU (GEM-X). On CPU-only boxes the test reports a
skip rather than a pass.

Inputs the test needs:

  tools/test_e2e/walking.mp4
        The fixture video. Not committed (16 MB). Downloaded from
        Google Drive on first run via the `MOVALYTICS_E2E_VIDEO_GDRIVE_ID`
        env var (or `--video PATH` to use a local copy).

  tools/test_e2e/expected/<joint>.csv
        The known-good clinical-angle outputs against which the test
        compares. Ships EMPTY: generate them once on a GPU box with
        `--regenerate-expected`, then commit. The authoritative accuracy
        check is the cohort-level `movalytics validate` (see
        docs/reproduce_paper.md); this is a single-video smoke test.

  GEM-X weights at lib/gemx/weights/
  (run `python tools/fetch_weights/fetch_weights.py`)

Run:

  python tools/test_e2e/test_e2e.py            # uses gdrive ID from env
  python tools/test_e2e/test_e2e.py --video /path/to/walking.mp4
  python tools/test_e2e/test_e2e.py --regenerate-expected
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent          # tools/test_e2e/
REPO_ROOT = HERE.parents[1]                     # repo root
DEFAULT_VIDEO = HERE / "walking.mp4"
EXPECTED_DIR = HERE / "expected"
WORKDIR = HERE / "_run"
WEIGHTS_DIR = REPO_ROOT / "lib" / "gemx" / "weights"
GEMX_DRIVER = REPO_ROOT / "tools" / "run_gemx" / "run_gemx.py"

ANGLE_TOLERANCE_DEG = 1e-3


def _ensure_video(args) -> Path:
    """Resolve the fixture video path.

    Order: explicit `--video`, fixture file already on disk, env var
    Google Drive ID, fail with hint.
    """
    if args.video is not None:
        if not args.video.exists():
            raise SystemExit(f"--video {args.video} does not exist")
        return args.video
    if DEFAULT_VIDEO.exists():
        return DEFAULT_VIDEO
    gid = os.environ.get("MOVALYTICS_E2E_VIDEO_GDRIVE_ID", "")
    if not gid:
        raise SystemExit(
            f"E2E fixture video not at {DEFAULT_VIDEO}.\n"
            f"Either:\n"
            f"  • pass --video /path/to/walking.mp4, or\n"
            f"  • set MOVALYTICS_E2E_VIDEO_GDRIVE_ID to the Google Drive\n"
            f"    file id and the test will download it via gdown."
        )
    try:
        import gdown
    except ImportError:
        print("Installing gdown …")
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "-q", "gdown"])
        import gdown  # noqa: F401
        import gdown
    HERE.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={gid}"
    print(f"[e2e] downloading walking.mp4 from {url}")
    gdown.download(url, str(DEFAULT_VIDEO), quiet=False)
    if not DEFAULT_VIDEO.exists():
        raise SystemExit("gdown finished but file not found")
    return DEFAULT_VIDEO


def _check_weights() -> None:
    needed = ["gem_soma.ckpt", "vitpose.pth", "sam3d_body.ckpt", "mhr_model.pt"]
    missing = [n for n in needed if not (WEIGHTS_DIR / n).exists()]
    if missing:
        raise SystemExit(
            f"GEM-X weights missing from {WEIGHTS_DIR}: {missing}\n"
            f"Run `python tools/fetch_weights/fetch_weights.py` first."
        )


def _check_cuda() -> None:
    try:
        import torch
    except ImportError:
        raise SystemExit("torch not installed; GEM-X needs CUDA-enabled torch")
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA not available. This test runs GEM-X end-to-end and "
            "needs a GPU. On a CPU-only box, run `movalytics extract` "
            "against a pre-computed rotation .npz instead."
        )
    # WSL2: NVIDIA Warp (used by SOMA's skeleton transfer) needs libcuda
    # visible. /usr/lib/wsl/lib holds the WSL CUDA stubs. Inject here so
    # callers don't have to set LD_LIBRARY_PATH themselves.
    wsl_libs = Path("/usr/lib/wsl/lib")
    if wsl_libs.is_dir():
        current = os.environ.get("LD_LIBRARY_PATH", "")
        if str(wsl_libs) not in current.split(":"):
            os.environ["LD_LIBRARY_PATH"] = f"{wsl_libs}:{current}" if current else str(wsl_libs)


def _run_gemx(video: Path) -> Path:
    """Drive GEM-X on `video`, return the path to the .npz output."""
    out_npz = WORKDIR / "rotations.npz"
    if out_npz.exists():
        print(f"[e2e] reusing existing {out_npz}")
        return out_npz
    # run_gemx walks a subject/camera/sequence layout; for a single-
    # video fixture we shape the inputs to match:
    #   Subject0/Videos/Cam1/InputMedia/walking/walking_sync.mp4.
    fake_root = WORKDIR / "fake_root"
    seq_dir = fake_root / "Subject0" / "Videos" / "Cam1" / "InputMedia" / "walking"
    seq_dir.mkdir(parents=True, exist_ok=True)
    target_video = seq_dir / "walking_sync.mp4"
    if not target_video.exists():
        target_video.symlink_to(video.resolve())
    out_dir = WORKDIR / "gemx_output"
    cmd = [
        sys.executable, str(GEMX_DRIVER),
        "--opencap-root", str(fake_root),
        "--weights-dir",  str(WEIGHTS_DIR),
        "--output-dir",   str(out_dir),
    ]
    print(f"[e2e] running GEM-X: {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(f"GEM-X driver failed (exit {proc.returncode})")
    produced = out_dir / "Subject0" / "walking_Cam1.npz"
    if not produced.exists():
        raise SystemExit(f"expected output not found at {produced}")
    shutil.copy(produced, out_npz)
    return out_npz


def _run_extract(npz: Path) -> Path:
    """Run `movalytics extract` on a `run_gemx` .npz directly.

    The .npz already carries `global_rots`, `rest_global_rots`, and
    `joint_names` in the schema `movalytics extract` consumes — no
    conversion needed.
    """
    out_dir = WORKDIR / "angles"
    cmd = ["movalytics", "extract", str(npz),
           "--out-dir", str(out_dir),
           "--fps", "60.0"]
    print(f"[e2e] running extract: {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(f"extract failed (exit {proc.returncode})")
    return out_dir


def _compare(actual_dir: Path, expected_dir: Path) -> int:
    """Diff `actual_dir/*.csv` against `expected_dir/*.csv`.

    Returns 0 on match, non-zero on first divergence.
    """
    expected = sorted(expected_dir.glob("*.csv"))
    if not expected:
        raise SystemExit(
            f"no expected CSVs at {expected_dir}; run with "
            f"`--regenerate-expected` after a verified pass.")
    fails: list[str] = []
    for ref in expected:
        cur = actual_dir / ref.name
        if not cur.exists():
            fails.append(f"{ref.name}: missing in actual output")
            continue
        df_ref = pd.read_csv(ref)
        df_cur = pd.read_csv(cur)
        if list(df_ref.columns) != list(df_cur.columns):
            fails.append(f"{ref.name}: columns differ "
                         f"(ref={list(df_ref.columns)}, "
                         f"cur={list(df_cur.columns)})")
            continue
        if len(df_ref) != len(df_cur):
            fails.append(f"{ref.name}: row count "
                         f"ref={len(df_ref)} vs cur={len(df_cur)}")
            continue
        for col in df_ref.columns:
            if col == "time_s":
                continue
            diff = (df_ref[col].to_numpy(dtype=float)
                    - df_cur[col].to_numpy(dtype=float))
            mask = np.isfinite(diff)
            if not mask.any():
                continue
            max_abs = float(np.max(np.abs(diff[mask])))
            if max_abs > ANGLE_TOLERANCE_DEG:
                worst = int(np.argmax(np.abs(diff)))
                fails.append(
                    f"{ref.name}: {col} diverges; max |Δ|={max_abs:.4f}° "
                    f"at frame {worst} "
                    f"(ref={df_ref[col].iloc[worst]:.4f}°, "
                    f"cur={df_cur[col].iloc[worst]:.4f}°)")
    if fails:
        print(f"[e2e] FAIL — {len(fails)} divergence(s):")
        for f in fails:
            print(f"  {f}")
        return 1
    print(f"[e2e] PASS — all DOFs match within {ANGLE_TOLERANCE_DEG}°")
    return 0


def _regenerate(actual_dir: Path) -> None:
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    for csv in sorted(actual_dir.glob("*.csv")):
        shutil.copy(csv, EXPECTED_DIR / csv.name)
    print(f"[e2e] regenerated {len(list(EXPECTED_DIR.glob('*.csv')))} "
          f"expected CSVs in {EXPECTED_DIR}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="e2e_test")
    parser.add_argument("--video", type=Path, default=None,
                        help="override the fixture video path.")
    parser.add_argument("--regenerate-expected", action="store_true",
                        help="overwrite tools/test_e2e/expected/*.csv with this "
                             "run's outputs. Use after a verified pass.")
    args = parser.parse_args(argv)

    _check_cuda()
    _check_weights()
    video = _ensure_video(args)
    WORKDIR.mkdir(parents=True, exist_ok=True)
    npz = _run_gemx(video)
    actual = _run_extract(npz)
    if args.regenerate_expected:
        _regenerate(actual)
        return 0
    return _compare(actual, EXPECTED_DIR)


if __name__ == "__main__":
    sys.exit(main())
