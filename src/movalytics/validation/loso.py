"""Leave-one-subject-out orchestrator (single machine).

Runs one calibration fit per subject (each with `held_out_subject=N`)
in parallel via a `ProcessPoolExecutor`, then aggregates the held-out
per-DOF (r, RMSE, bias) across all folds into a single LOSO report.

Honest cross-subject accuracy: each fold's calibration is fit on N-1
subjects and evaluated on the held-out subject's trials. Aggregation
reports mean ± SD across the N folds per (joint, DOF).

Output: a single JSON payload with per-fold detail + per-DOF aggregate.
Wall time on the OpenCap LabValidation cohort (9 folds) is roughly
30–60 min on an 8-core laptop, depending on Phase 2 convergence per
fold.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from movalytics.calibrate import CalibrationError, calibrate
from movalytics.validation.bundle import Bundle


def _run_one_fold(bundle_root: str, subject: int,
                  cohort: str | None) -> tuple[int, dict]:
    """Run + collect one fold. Returns (subject, payload).

    Re-opens the bundle inside the worker process so each fold is
    self-contained (`Bundle` itself is a thin handle; the parquet reads
    happen per-call).
    """
    print(f"[loso] starting fold for held-out subject {subject} ...",
          flush=True)
    bundle = Bundle.open(bundle_root)
    payload = calibrate(bundle, cohort=cohort, held_out_subject=subject)
    print(f"[loso] fold {subject} complete: "
          f"held-out total_r={payload.get('held_out', {}).get('total_r', '—')}",
          flush=True)
    return subject, payload


def aggregate_folds(folds: list[tuple[int, dict]]) -> dict:
    """Combine per-fold held-out metrics into a single LOSO report.

    Output structure:
        {
          "subjects": [N], "n_folds": int,
          "per_dof": {
              "joint/dof": {
                  "r_mean": float, "r_sd": float,
                  "rmse_mean": float, "rmse_sd": float,
                  "bias_mean": float, "bias_sd": float,
                  "n_folds_present": int,
                  "per_fold": [{"subject": int, "r": float, "rmse": float,
                                "bias": float}, ...]
              }
          },
          "total_r_held_mean": float, "total_r_held_sd": float,
          "fit_totals": {"r_fit_mean": ..., "r_fit_sd": ...},
        }

    Bilateral mirroring means L and R share axes; they're still reported
    as separate rows in `per_dof` because the signs differ per side and
    the validation cohort sees them as separate channels.
    """
    by_dof: dict[str, list[tuple[int, dict]]] = {}
    fold_totals_held: list[float] = []
    fold_totals_fit: list[float] = []
    subjects_seen: list[int] = []
    for sub, payload in folds:
        subjects_seen.append(sub)
        fold_totals_fit.append(payload.get("_total_r", float("nan")))
        ho = payload.get("held_out", {})
        if not ho:
            continue
        fold_totals_held.append(ho.get("total_r", float("nan")))
        for base, joint_block in ho.get("by_joint", {}).items():
            for side_dof, cell in joint_block.items():
                by_dof.setdefault(side_dof, []).append((sub, cell))
    per_dof: dict = {}
    for side_dof, fold_list in by_dof.items():
        rs = np.asarray([c["r"] for _, c in fold_list
                         if c.get("r") is not None], dtype=float)
        rmses = np.asarray([c["rmse"] for _, c in fold_list
                            if c.get("rmse") is not None
                            and np.isfinite(c["rmse"])], dtype=float)
        biases = np.asarray([c["bias"] for _, c in fold_list
                             if c.get("bias") is not None], dtype=float)
        per_fold = [{"subject": s, "r": c.get("r"),
                     "rmse": c.get("rmse"), "bias": c.get("bias")}
                    for s, c in fold_list]
        per_dof[side_dof] = {
            "r_mean":    round(float(rs.mean()), 4) if rs.size else None,
            "r_sd":      round(float(rs.std()), 4) if rs.size else None,
            "rmse_mean": round(float(rmses.mean()), 3) if rmses.size else None,
            "rmse_sd":   round(float(rmses.std()), 3) if rmses.size else None,
            "bias_mean": round(float(biases.mean()), 3) if biases.size else None,
            "bias_sd":   round(float(biases.std()), 3) if biases.size else None,
            "n_folds_present": len(per_fold),
            "per_fold":  per_fold,
        }
    return {
        "subjects": subjects_seen,
        "n_folds": len(folds),
        "total_r_held_mean": round(float(np.mean(fold_totals_held)), 3)
            if fold_totals_held else None,
        "total_r_held_sd": round(float(np.std(fold_totals_held)), 3)
            if fold_totals_held else None,
        "fit_totals": {
            "r_fit_mean": round(float(np.mean(fold_totals_fit)), 3)
                if fold_totals_fit else None,
            "r_fit_sd": round(float(np.std(fold_totals_fit)), 3)
                if fold_totals_fit else None,
        },
        "per_dof": per_dof,
    }


def run(bundle: Bundle, cohort: str | None,
        output_path: Path,
        subjects: list[int] | None = None,
        max_workers: int | None = None) -> dict:
    """Run all LOSO folds in parallel, aggregate, write JSON.

    `subjects=None` auto-detects from the bundle's index (one fold per
    subject present); pass an explicit list to restrict.
    """
    if subjects is None:
        subjects = sorted(int(s) for s in bundle.index()["subject_id"].unique())
    if not subjects:
        raise CalibrationError("no subjects found in bundle")
    print(f"[loso] bundle {bundle.root}, {len(subjects)} subjects: {subjects}",
          flush=True)
    n_workers = max_workers or min(len(subjects), 4)
    print(f"[loso] running {len(subjects)} folds with {n_workers} workers ...",
          flush=True)
    folds: list[tuple[int, dict]] = []
    bundle_str = str(bundle.root)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_run_one_fold, bundle_str, sub, cohort): sub
                   for sub in subjects}
        for fut in as_completed(futures):
            sub = futures[fut]
            try:
                folds.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                print(f"[loso] fold {sub} FAILED: {exc}", file=sys.stderr,
                      flush=True)
    if not folds:
        raise CalibrationError("all LOSO folds failed")
    report = aggregate_folds(folds)
    payload = {
        "loso_summary": report,
        "folds": {str(sub): payload for sub, payload in folds},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[loso] wrote {output_path}", flush=True)
    _print_summary(report)
    return payload


def _print_summary(report: dict) -> None:
    print()
    print("=" * 72)
    print(f"LOSO summary — {report['n_folds']} folds "
          f"(subjects {report['subjects']})")
    print("=" * 72)
    print(f"fit-time total_r:    {report['fit_totals']['r_fit_mean']} "
          f"± {report['fit_totals']['r_fit_sd']}")
    print(f"held-out total_r:    {report['total_r_held_mean']} "
          f"± {report['total_r_held_sd']}")
    overfit_gap = (report['fit_totals']['r_fit_mean'] or 0) - \
                  (report['total_r_held_mean'] or 0)
    print(f"overfit gap (fit - held): {overfit_gap:.3f}")
    print()
    print(f"  {'DOF':<24s} {'r_held':>14s} {'RMSE_held':>14s} "
          f"{'bias_held':>14s} {'n':>4s}")
    print("  " + "-" * 76)
    for key in sorted(report["per_dof"]):
        cell = report["per_dof"][key]
        r_str = (f"{cell['r_mean']:+.3f}±{cell['r_sd']:.3f}"
                 if cell['r_mean'] is not None else "—")
        rmse_str = (f"{cell['rmse_mean']:6.2f}±{cell['rmse_sd']:.2f}"
                    if cell['rmse_mean'] is not None else "—")
        bias_str = (f"{cell['bias_mean']:+6.2f}±{cell['bias_sd']:.2f}"
                    if cell['bias_mean'] is not None else "—")
        print(f"  {key:<24s} {r_str:>14s} {rmse_str:>14s} "
              f"{bias_str:>14s} {cell['n_folds_present']:>4d}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movalytics.loso")
    parser.add_argument("bundle", type=Path,
                        help="path to the local validation bundle "
                             "(see docs/data_format.md)")
    parser.add_argument("--cohort", default=None,
                        help="activity bucket (walking, squats, sit_to_stand, "
                             "drop_jump). Default: all activities.")
    parser.add_argument("--subjects",
                        help="comma-separated subject IDs (default: every "
                             "subject in the bundle).")
    parser.add_argument("--output", type=Path,
                        default=Path("loso_report.json"))
    parser.add_argument("--workers", type=int, default=None,
                        help="parallel worker count (default: min(folds, 4))")
    args = parser.parse_args(argv)
    bundle = Bundle.open(args.bundle)
    subjects = ([int(s) for s in args.subjects.split(",")]
                if args.subjects else None)
    run(bundle, args.cohort, args.output, subjects=subjects,
        max_workers=args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
