"""Single CLI entry point dispatching to library subcommands.

Usage:
    movalytics list-calibrations
    movalytics extract         <input.npz>     [--calibration NAME | --mapping PATH]
    movalytics build-bundle    (--gemx-output PATH | --rotations-csv-dir PATH)
                                --gt-csv-dir PATH --bundle-out PATH
    movalytics calibrate       <bundle>        [--cohort COHORT] [--held-out N]
    movalytics loso            <bundle>        [--cohort COHORT] [--subjects ...]
    movalytics validate        <bundle> <loso> [--matched-camera Cam1]
    movalytics waveforms       <bundle>        [--camera Cam1] [--calibration NAME | --mapping PATH]

`--calibration NAME` picks from the registry (`movalytics list-calibrations` lists
options); `--mapping PATH` loads a custom JSON. Mutually exclusive.

External workflow scripts (body-model driver, weight downloader,
end-to-end paper reproduction, regression test) live under `tools/`
— see `tools/README.md`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _resolve_mapping(args):
    """Resolve --calibration NAME / --mapping PATH (mutually exclusive)."""
    from movalytics.mapping import load_mapping
    from movalytics.calibrations import load_calibration

    name = getattr(args, "calibration", None)
    mapping_path = getattr(args, "mapping", None)
    if name and mapping_path:
        raise SystemExit("--calibration and --mapping are mutually exclusive")
    if mapping_path:
        return load_mapping(mapping_path)
    return load_calibration(name) if name else load_calibration()


def _list_calibrations(argv: list[str]) -> int:
    from movalytics.calibrations import DEFAULT_CALIBRATION, list_calibrations
    names = list_calibrations()
    if not names:
        print("no registered calibrations found")
        return 1
    for n in names:
        marker = "  (default)" if n == DEFAULT_CALIBRATION else ""
        print(f"  {n}{marker}")
    return 0


def _calibrate(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="movalytics calibrate")
    parser.add_argument("bundle", type=Path,
                        help="path to the local validation bundle "
                             "(see docs/data_format.md).")
    parser.add_argument("--cohort", default=None,
                        help="activity bucket (walking, squats, sit_to_stand, "
                             "drop_jump). Default: all activities.")
    parser.add_argument("--held-out", type=int, default=None,
                        help="LOSO fold: exclude this subject from the fit; "
                             "score them after the fit with the fitted axes.")
    parser.add_argument("--output", type=Path, default=Path("calibration.json"),
                        help="output JSON path for the fitted calibration.")
    args = parser.parse_args(argv)
    from movalytics.validation.bundle import Bundle
    from movalytics.calibrate import calibrate
    bundle = Bundle.open(args.bundle)
    payload = calibrate(bundle, cohort=args.cohort,
                        held_out_subject=args.held_out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"[calibrate] {len(payload['joints'])} joints, "
          f"total_r={payload['_total_r']}")
    print(f"[calibrate] wrote {args.output}")
    return 0


def _loso(argv: list[str]) -> int:
    from movalytics.validation.loso import main as loso_main
    return loso_main(argv)


def _validate(argv: list[str]) -> int:
    from movalytics.validation.validate import main as validate_main
    return validate_main(argv)


def _waveforms(argv: list[str]) -> int:
    from movalytics.validation.waveforms import main as waveforms_main
    return waveforms_main(argv)


def _extract(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="movalytics extract")
    parser.add_argument("input", type=Path,
                        help="path to a .npz file with these arrays: "
                             "'global_rots' (T, J, 3, 3) world-frame "
                             "segment rotations, 'rest_global_rots' (J, 3, 3) "
                             "rest-pose segment rotations, 'joint_names' (J,) "
                             "string array of segment names. Optionally "
                             "'com_velocity' (T, 3) for pelvis transverse "
                             "rotation via COM-yaw.")
    parser.add_argument("--calibration", default=None,
                        help="name of a registered calibration "
                             "(see `movalytics list-calibrations`).")
    parser.add_argument("--mapping", type=Path, default=None,
                        help="explicit path to a calibration JSON. "
                             "Mutually exclusive with --calibration.")
    parser.add_argument("--out-dir", type=Path, default=Path("angles"),
                        help="output directory (one CSV per joint).")
    parser.add_argument("--fps", type=float, default=60.0)
    args = parser.parse_args(argv)

    import numpy as np
    from movalytics.kinematics import extract_clinical_angles

    mapping = _resolve_mapping(args)
    blob = np.load(args.input, allow_pickle=False)
    if not hasattr(blob, "files"):
        raise SystemExit(
            "Input must be an .npz with arrays 'global_rots', "
            "'rest_global_rots', 'joint_names'."
        )
    com_velocity = blob["com_velocity"] if "com_velocity" in blob.files else None
    angles_per_joint = extract_clinical_angles(
        blob["global_rots"], blob["rest_global_rots"],
        list(blob["joint_names"]), fps=args.fps,
        com_velocity=com_velocity, mapping=mapping,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for joint, df in angles_per_joint.items():
        out_path = args.out_dir / f"{joint}.csv"
        df.to_csv(out_path, index=False)
    print(f"[extract] wrote {len(angles_per_joint)} joint CSVs to {args.out_dir}")
    return 0


def _build_bundle(argv: list[str]) -> int:
    from movalytics.validation.bundle_build import main as bb_main
    return bb_main(argv)


_COMMANDS = {
    "list-calibrations": _list_calibrations,
    "extract":           _extract,
    "build-bundle":      _build_bundle,
    "calibrate":         _calibrate,
    "loso":              _loso,
    "validate":          _validate,
    "waveforms":         _waveforms,
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[0]
    if cmd not in _COMMANDS:
        print(f"unknown subcommand: {cmd!r}", file=sys.stderr)
        print(__doc__, file=sys.stderr)
        return 2
    return _COMMANDS[cmd](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
