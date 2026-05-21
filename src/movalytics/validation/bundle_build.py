"""Build a validation bundle from body-model outputs + reference-angle CSVs.

Thin orchestrator over `movalytics.sources.*` adapters. Reference
angles arrive in our canonical CSV schema (see `docs/calibrate.md`);
Movalytics does not parse OpenSim `.mot`, Vicon, or other IK outputs
— convert those upstream.

CLI: `movalytics build-bundle …`.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from movalytics.sources import csv as csv_src
from movalytics.sources import gemx


_FILENAME_RE = re.compile(r"^(?P<seq>.+)_(?P<cam>Cam\d+)\.npz$")


def parse_activity(sequence_id: str) -> str:
    s = sequence_id.lower()
    if "walking" in s:
        return "walking"
    if s.startswith("dj") or "drop_jump" in s:
        return "drop_jump"
    if "squat" in s:
        return "squats"
    if "sts" in s or "sit_to_stand" in s:
        return "sit_to_stand"
    return "other"


def collect_rotations(gemx_output: Path | None,
                      rotations_csv_dir: Path | None,
                      ) -> tuple[list[dict], list[dict]]:
    """Return `(rotation_rows, index_rows)`.

    Index built from rotation rows: one row per
    `(subject, sequence, camera)` with derived activity and n_frames.
    """
    rotation_rows: list[dict] = []
    if gemx_output is not None:
        npz_files = sorted(gemx_output.glob("Subject*/*.npz"))
        if not npz_files:
            raise SystemExit(f"no .npz files under {gemx_output}")
        for npz in npz_files:
            sub_id = int(npz.parent.name.removeprefix("Subject"))
            m = _FILENAME_RE.match(npz.name)
            if not m:
                print(f"  skip (unparseable filename): {npz.name}",
                      file=sys.stderr)
                continue
            rotation_rows.extend(
                gemx.read_npz(npz, sub_id, m.group("seq"), m.group("cam"))
            )
    elif rotations_csv_dir is not None:
        rotation_rows = csv_src.read_rotations_dir(rotations_csv_dir)
    else:
        raise SystemExit(
            "must supply either --gemx-output or --rotations-csv-dir")

    key_max_frame: dict[tuple, int] = {}
    for r in rotation_rows:
        key = (r["subject_id"], r["sequence_id"], r["camera"])
        key_max_frame[key] = max(key_max_frame.get(key, -1), r["frame_idx"])
    index_rows = [
        {"subject_id": s, "sequence_id": seq, "camera": cam,
         "activity":   parse_activity(seq),
         "n_frames":   nf + 1}
        for (s, seq, cam), nf in sorted(key_max_frame.items())
    ]
    return rotation_rows, index_rows


def write_bundle(bundle_out: Path,
                 rotation_rows: list[dict],
                 index_rows: list[dict],
                 gt_rows: list[dict],
                 fps: float) -> None:
    bundle_out.mkdir(parents=True, exist_ok=True)
    for row in index_rows:
        row["fps"] = float(fps)
    pd.DataFrame(index_rows).sort_values(
        ["subject_id", "sequence_id", "camera"]
    ).to_parquet(bundle_out / "index.parquet", index=False)
    pd.DataFrame(rotation_rows).sort_values(
        ["subject_id", "sequence_id", "camera", "joint", "frame_idx"]
    ).to_parquet(bundle_out / "rotations.parquet",
                 index=False, compression="snappy")
    pd.DataFrame(gt_rows).sort_values(
        ["subject_id", "sequence_id", "joint", "dof", "frame_idx"]
    ).to_parquet(bundle_out / "gt_angles.parquet",
                 index=False, compression="snappy")
    (bundle_out / "README.md").write_text(_BUNDLE_README)


def build_bundle(*,
                 gemx_output: Path | None = None,
                 rotations_csv_dir: Path | None = None,
                 gt_csv_dir: Path,
                 bundle_out: Path,
                 fps: float = 100.0) -> None:
    """Build a bundle. Pass one rotation source + GT CSV dir."""
    rotation_rows, index_rows = collect_rotations(
        gemx_output, rotations_csv_dir)
    print(f"[build-bundle] {len(index_rows)} trials, "
          f"{len(rotation_rows):,} rotation rows")
    gt_rows = csv_src.read_gt_dir(gt_csv_dir)
    print(f"[build-bundle] {len(gt_rows):,} gt rows")
    if not gt_rows:
        raise SystemExit(
            f"no GT rows under {gt_csv_dir}/ — bundle is unusable without "
            f"reference angles. Convert your OpenSim `.mot` (or other IK "
            f"source) to the canonical CSV schema first; see "
            f"docs/calibrate.md.")
    write_bundle(bundle_out, rotation_rows, index_rows, gt_rows, fps)
    print(f"[build-bundle] wrote bundle to {bundle_out}")


# ── CLI ────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movalytics build-bundle")
    rot = parser.add_mutually_exclusive_group(required=True)
    rot.add_argument("--gemx-output", type=Path,
                     help="directory with per-trial GEM-X .npz files.")
    rot.add_argument("--rotations-csv-dir", type=Path,
                     help="alternative: directory of per-trial rotation CSVs.")
    parser.add_argument("--gt-csv-dir", type=Path, required=True,
                        help="directory of per-trial reference-angle CSVs; "
                             "schema: subject_id, sequence_id, frame_idx, "
                             "joint, dof, value_deg.")
    parser.add_argument("--bundle-out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=100.0)
    args = parser.parse_args(argv)
    build_bundle(
        gemx_output=args.gemx_output,
        rotations_csv_dir=args.rotations_csv_dir,
        gt_csv_dir=args.gt_csv_dir,
        bundle_out=args.bundle_out,
        fps=args.fps,
    )
    return 0


_BUNDLE_README = """# Movalytics validation bundle

Three parquet files plus this README:

- `index.parquet`     — trial index (subject, sequence, camera, activity, n_frames, fps)
- `rotations.parquet` — per-segment rotation matrices, one row per (trial, frame, joint)
- `gt_angles.parquet` — reference clinical angles per (trial, frame, joint, DOF)

Schema documented at <https://github.com/Babon-Innovations-b-v/movalytics/blob/main/docs/calibrate.md>.

If you used OpenCap LabValidation (<https://simtk.org/projects/opencap>):
the reference angles are derived data, © Stanford NMBL, CC BY-NC 4.0.
Cite Uhlrich et al., 2023, PLOS Comput Biol when using them.
"""


if __name__ == "__main__":
    sys.exit(main())
