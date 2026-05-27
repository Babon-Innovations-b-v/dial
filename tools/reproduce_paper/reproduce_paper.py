"""End-to-end paper-reproduction orchestrator.

CLI: `python tools/reproduce_paper/reproduce_paper.py …`.

Wraps the flow into one command with pre-flight checks and
skip-if-exists per step. Fails fast on missing prerequisites with
actionable messages.

Required inputs from the user:
- `--opencap-root` — root of the input video tree in the layout
                     `tools/run_gemx/run_gemx.py` consumes (the
                     OpenCap LabValidation cohort is the canonical
                     example; see its module docstring).
- `--gt-csv-dir`   — reference angles already converted to the canonical
                     CSV schema (see `docs/calibrate.md`). Movalytics does
                     not parse OpenSim `.mot`; that conversion is upstream.

Steps:
  1. Verify GT CSV dir exists (else: fail with hint).
  2. Run GEM-X on every video (skip per-trial if output exists; the
     OpenCap-root and weights checks only run when GEM-X actually runs,
     so pre-staged `gemx_output/` skips both).
  3. Build bundle (skip if exists).
  4. Run LOSO orchestrator (skip if report exists).
  5. Run validate (always — quick).
  6. Run waveforms (always — quick).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
GEMX_WEIGHTS = REPO_ROOT / "lib" / "gemx" / "weights"
GEMX_DRIVER = REPO_ROOT / "tools" / "run_gemx" / "run_gemx.py"


def _check_opencap(root: Path) -> None:
    if not root.is_dir():
        raise SystemExit(
            f"OpenCap root {root} does not exist.\n"
            "Download LabValidation manually from "
            "https://simtk.org/projects/opencap and unpack into a "
            "directory with `Subject*/` subfolders, then pass it via "
            "--opencap-root."
        )
    subs = sorted(root.glob("Subject*"))
    if not subs:
        raise SystemExit(
            f"OpenCap root {root} contains no Subject* directories. "
            f"Expected layout: {root}/Subject2/, Subject3/, …"
        )
    print(f"[reproduce] OpenCap root ok: {len(subs)} subjects")


def _check_weights(weights_dir: Path) -> None:
    needed = ["gem_soma.ckpt", "vitpose.pth", "sam3d_body.ckpt", "mhr_model.pt"]
    missing = [n for n in needed if not (weights_dir / n).exists()]
    if missing:
        raise SystemExit(
            f"GEM-X weights missing from {weights_dir}: {missing}\n"
            "Run `python tools/fetch_weights/fetch_weights.py` first, "
            "or set MOVALYTICS_WEIGHTS_URL and re-run."
        )
    print(f"[reproduce] GEM-X weights ok at {weights_dir}")


def _step_run_gemx(opencap_root: Path, gemx_output: Path,
                   weights_dir: Path,
                   camera: str | None,
                   exclude_drop_jump: bool) -> None:
    if gemx_output.is_dir() and any(gemx_output.glob("Subject*/*.npz")):
        print(f"[reproduce] GEM-X output already present at {gemx_output}; "
              f"skipping (delete to force rerun)")
        return
    _check_opencap(opencap_root)
    _check_weights(weights_dir)
    if not GEMX_DRIVER.exists():
        raise SystemExit(f"GEM-X driver not found at {GEMX_DRIVER}")
    cmd = [
        sys.executable, str(GEMX_DRIVER),
        "--opencap-root", str(opencap_root),
        "--weights-dir",  str(weights_dir),
        "--output-dir",   str(gemx_output),
    ]
    if camera:
        cmd += ["--cameras", camera]
    if exclude_drop_jump:
        cmd += ["--exclude-activities", "drop_jump"]
    print(f"[reproduce] running GEM-X (CUDA, hours): {' '.join(cmd)}")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise SystemExit(f"GEM-X driver failed with exit {rc}")


def _step_build_bundle(gemx_output: Path, gt_csv_dir: Path,
                       bundle: Path, fps: float) -> None:
    if (bundle / "rotations.parquet").exists():
        print(f"[reproduce] bundle already present at {bundle}; skipping")
        return
    from movalytics.validation.bundle_build import build_bundle
    print(f"[reproduce] building bundle → {bundle}")
    build_bundle(
        gemx_output=gemx_output,
        gt_csv_dir=gt_csv_dir,
        bundle_out=bundle,
        fps=fps,
    )


def _step_loso(bundle: Path, loso_report: Path) -> None:
    if loso_report.exists():
        print(f"[reproduce] LOSO report already present at {loso_report}; "
              f"skipping")
        return
    from movalytics.validation.bundle import Bundle
    from movalytics.validation.loso import run as run_loso
    print(f"[reproduce] LOSO orchestrator → {loso_report}")
    run_loso(Bundle.open(bundle), cohort=None, output_path=loso_report)


def _step_validate(bundle: Path, loso_report: Path, output: Path,
                   matched_camera: str) -> None:
    from movalytics.validation.bundle import Bundle
    from movalytics.validation.validate import _print_tables, validate
    print(f"[reproduce] validate → {output}")
    result = validate(
        Bundle.open(bundle),
        json.loads(loso_report.read_text()),
        matched_camera=matched_camera,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    _print_tables(result)


def _step_waveforms(bundle: Path, output_dir: Path, camera: str) -> None:
    from movalytics.validation.bundle import Bundle
    from movalytics.calibrations import load_calibration
    from movalytics.validation.waveforms import generate_figures
    print(f"[reproduce] waveforms → {output_dir}")
    generate_figures(
        Bundle.open(bundle),
        load_calibration(),
        camera,
        output_dir,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movalytics reproduce-paper")
    parser.add_argument("--opencap-root", type=Path, required=True,
                        help="OpenCap LabValidation root (videos).")
    parser.add_argument("--gt-csv-dir", type=Path, required=True,
                        help="reference angles in the canonical CSV schema "
                             "(see docs/calibrate.md). One CSV per trial; "
                             "Movalytics does not parse OpenSim .mot.")
    parser.add_argument("--workdir", type=Path, default=Path("./_reproduce"),
                        help="staging directory for GEM-X outputs, the "
                             "bundle, the LOSO report, and the artefacts. "
                             "Default: ./_reproduce")
    parser.add_argument("--weights-dir", type=Path, default=GEMX_WEIGHTS)
    parser.add_argument("--camera", default="Cam1",
                        help="camera view for validate/waveforms.")
    parser.add_argument("--matched-envelope-only", action="store_true",
                        help="restrict GEM-X to Cam1 + non-jumping (much "
                             "faster; enough for Table 1).")
    parser.add_argument("--fps", type=float, default=100.0)
    args = parser.parse_args(argv)
    if not args.gt_csv_dir.is_dir():
        raise SystemExit(
            f"--gt-csv-dir {args.gt_csv_dir} does not exist. Convert your "
            f"reference-angle source (e.g. OpenSim .mot, Vicon, …) to the "
            f"canonical CSV schema first; see docs/calibrate.md."
        )

    workdir = args.workdir
    workdir.mkdir(parents=True, exist_ok=True)
    gemx_output = workdir / "gemx_output"
    bundle = workdir / "validation_data"
    loso_report = workdir / "loso_report.json"
    tables = workdir / "validation_tables.json"
    waveforms_dir = workdir / "waveforms"

    _step_run_gemx(args.opencap_root, gemx_output, args.weights_dir,
                   camera=args.camera if args.matched_envelope_only else None,
                   exclude_drop_jump=args.matched_envelope_only)
    _step_build_bundle(gemx_output, args.gt_csv_dir, bundle, args.fps)
    _step_loso(bundle, loso_report)
    _step_validate(bundle, loso_report, tables, args.camera)
    _step_waveforms(bundle, waveforms_dir, args.camera)
    print()
    print(f"[reproduce] all done. artefacts under {workdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
