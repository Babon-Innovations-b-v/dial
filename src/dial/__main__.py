"""Single CLI entry point dispatching to library subcommands.

Usage:
    dial list-calibrations
    dial extract         <input.npz>     [--calibration NAME | --mapping PATH]
    dial reference      <job.json> --subject N --sequence ID --out GT.csv
    dial isb-table       <soma_template.npz> --osim <lab_model.osim> --out soma_isb_joints.json
    dial from-soma      <soma.npz> --out DIR/SubjectN/SEQ_CamK.npz [--rate 30]
    dial build-bundle    (--gemx-output PATH | --rotations-csv-dir PATH)
                                --gt-csv-dir PATH --bundle-out PATH
    dial calibrate       <bundle>        [--cohort COHORT] [--held-out N]
    dial loso            <bundle>        [--cohort COHORT] [--subjects ...]
    dial validate        <bundle> <loso> [--matched-camera Cam1]
    dial waveforms       <bundle>        [--camera Cam1] [--calibration NAME | --mapping PATH]

`--calibration NAME` picks from the registry (`dial list-calibrations` lists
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
    from dial.mapping import load_mapping
    from dial.calibrations import load_calibration

    name = getattr(args, "calibration", None)
    mapping_path = getattr(args, "mapping", None)
    if name and mapping_path:
        raise SystemExit("--calibration and --mapping are mutually exclusive")
    if mapping_path:
        return load_mapping(mapping_path)
    return load_calibration(name) if name else load_calibration()


def _list_calibrations(argv: list[str]) -> int:
    from dial.calibrations import DEFAULT_CALIBRATION, list_calibrations
    names = list_calibrations()
    if not names:
        print("no registered calibrations found")
        return 1
    for n in names:
        marker = "  (default)" if n == DEFAULT_CALIBRATION else ""
        print(f"  {n}{marker}")
    return 0


def _calibrate(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="dial calibrate")
    parser.add_argument("bundle", type=Path,
                        help="path to the local validation bundle "
                             "(see docs/calibrate.md).")
    parser.add_argument("--cohort", default=None,
                        help="activity bucket (walking, squats, sit_to_stand, "
                             "drop_jump). Default: all activities.")
    parser.add_argument("--held-out", type=int, default=None,
                        help="LOSO fold: exclude this subject from the fit; "
                             "score them after the fit with the fitted axes.")
    parser.add_argument("--output", type=Path, default=Path("calibration.json"),
                        help="output JSON path for the fitted calibration.")
    parser.add_argument("--fixed-rest", type=Path, default=None,
                        help="a trial .npz whose rest_global_rots is the bodies' rest: read Phases 1-2 and the "
                             "offsets from the SOMA -> lab model table (dial.calibrate.fixed) and fit only the "
                             "weights.")
    parser.add_argument("--fit-tilt", action="store_true",
                        help="with --fixed-rest: let each side's table axes lean to fit the bundle (Phase 2 on the "
                             "table's start), for the body model's own systematic lean.")
    parser.add_argument("--free-offsets", action="store_true",
                        help="with --fixed-rest: fit each offset as a free intercept instead of the table's zero, "
                             "for a reference whose neutral is not the table's (motor's model angles).")
    args = parser.parse_args(argv)
    import numpy as np
    from dial.validation.bundle import Bundle
    from dial.calibrate import calibrate
    from dial.calibrate.fixed import fixed_calibration
    bundle = Bundle.open(args.bundle)
    fixed = None
    if args.fixed_rest is not None:
        with np.load(args.fixed_rest) as trial:
            fixed = fixed_calibration([str(name) for name in trial["joint_names"]], trial["rest_global_rots"])
        if args.free_offsets:
            fixed = (*fixed[:2], None)
    payload = calibrate(bundle, cohort=args.cohort,
                        held_out_subject=args.held_out, fixed=fixed, fit_tilt=args.fit_tilt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"[calibrate] {len(payload['joints'])} joints, "
          f"total_r={payload['_total_r']}")
    print(f"[calibrate] wrote {args.output}")
    return 0


def _loso(argv: list[str]) -> int:
    from dial.validation.loso import main as loso_main
    return loso_main(argv)


def _validate(argv: list[str]) -> int:
    from dial.validation.validate import main as validate_main
    return validate_main(argv)


def _waveforms(argv: list[str]) -> int:
    from dial.validation.waveforms import main as waveforms_main
    return waveforms_main(argv)


def _extract(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="dial extract")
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
                             "(see `dial list-calibrations`).")
    parser.add_argument("--mapping", type=Path, default=None,
                        help="explicit path to a calibration JSON. "
                             "Mutually exclusive with --calibration.")
    parser.add_argument("--out-dir", type=Path, default=Path("angles"),
                        help="output directory (one CSV per joint).")
    parser.add_argument("--fps", type=float, default=60.0)
    args = parser.parse_args(argv)

    import numpy as np
    from dial.kinematics import extract_clinical_angles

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


def _reference(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="dial reference")
    parser.add_argument("job", type=Path,
                        help="a SOMA clip in MOTOR's job format: job.json whose person "
                             "carries rig, segments and a targets .npz (world, points, faces).")
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--sequence", required=True,
                        help="sequence id; start it with the activity (walking, squats, "
                             "sit_to_stand, drop_jump) so cohorts group it.")
    parser.add_argument("--person", default=None,
                        help="the person's name in the job (default: the first).")
    parser.add_argument("--out", type=Path, required=True,
                        help="output CSV in the canonical ground-truth schema.")
    args = parser.parse_args(argv)
    from dial.reference import job_reference
    rows = job_reference(args.job, args.subject, args.sequence, args.person)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    print(f"[reference] {rows.frame_idx.nunique()} frames, {len(rows)} rows -> {args.out}")
    return 0


def _isb_table(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="dial isb-table")
    parser.add_argument("template", type=Path,
                        help="SOMA's template body: names, bind (joints x 4 x 4), points and faces (LOD low) at its "
                             "bind.")
    parser.add_argument("--osim", type=Path, required=True,
                        help="the lab reference's OpenSim model (LaiUhlrich2022.osim for OpenCap LabValidation); "
                             "each joint's rotation chain is copied from it.")
    parser.add_argument("--out", type=Path, required=True,
                        help="the lookup table JSON (src/dial/reference/soma_isb_joints.json).")
    parser.add_argument("--source", default="", help="where the template came from, written into the table.")
    args = parser.parse_args(argv)
    import numpy as np
    from dial.reference import lab_model, table_from_turns, turns
    with np.load(args.template) as template:
        found = turns([str(name) for name in template["names"]], template["bind"], template["points"],
                      template["faces"])
    args.out.write_text(json.dumps(table_from_turns(found, lab_model(args.osim), args.source), indent=1))
    print(f"[isb-table] {len(found)} ISB frames -> {args.out}")
    return 0


def _from_soma(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="dial from-soma")
    parser.add_argument("soma", type=Path, help="a GEM-X SOMA body (SCORE's on_gemx.py soma.npz).")
    parser.add_argument("--out", type=Path, required=True,
                        help="the trial .npz, laid as <dir>/Subject<N>/<sequence>_Cam<k>.npz for build-bundle.")
    parser.add_argument("--rate", type=float, default=30.0,
                        help="the reference's frame rate: GEM-X's 30 Hz frames are matched to it by time.")
    args = parser.parse_args(argv)
    from dial.sources.soma_npz import trial_from_soma
    print(f"[from-soma] wrote {trial_from_soma(args.soma, args.out, args.rate)}")
    return 0


def _build_bundle(argv: list[str]) -> int:
    from dial.validation.bundle_build import main as bb_main
    return bb_main(argv)


_COMMANDS = {
    "list-calibrations": _list_calibrations,
    "extract":           _extract,
    "reference":         _reference,
    "isb-table":         _isb_table,
    "from-soma":         _from_soma,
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
