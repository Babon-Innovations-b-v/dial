"""Movalytics — clinical-angle extraction from parametric body models.

Public API:

  from movalytics import (
      Bundle,                    # local validation-data reader
      Mapping, JointMapping,     # calibration schema
      load_mapping, save_mapping,
      list_calibrations, load_calibration,   # registry of pre-fitted calibrations
      calibrate,                 # three-phase fit
      extract_clinical_angles,   # runtime extraction
      validate,                  # matched-envelope per-DOF aggregator
      generate_waveforms,        # Appendix B figures
      run_loso,                  # leave-one-subject-out orchestrator
  )

Submodule layout:

  movalytics.bundle      — `Bundle.open(path)`; trials, rotations, GT.
  movalytics.mapping     — `Mapping`, `JointMapping`, `DOFEntry`, IO.
  movalytics.offsets     — documented zero-point offsets per joint.
  movalytics.signals     — per-trial signal primitives (lag, filter, spike, metrics).
  movalytics.kinematics  — extraction (rotations → clinical angles).
  movalytics.calibrate   — three-phase calibration fit.
  movalytics.loso        — LOSO orchestrator.
  movalytics.validate    — matched-envelope aggregator (Table 1).
  movalytics.waveforms   — Appendix B figures.

Most callers want `Bundle` + `calibrate` + `extract_clinical_angles`.
"""
from movalytics.validation.bundle import Bundle
from movalytics.calibrate import CalibrationError, calibrate
from movalytics.kinematics import (
    extract_clinical_angles,
    extract_joint_positions_per_joint,
    extract_motion_matrices_per_joint,
)
from movalytics.validation.loso import run as run_loso
from movalytics.mapping import (
    DOFEntry,
    JointMapping,
    Mapping,
    load_mapping,
    save_mapping,
)
from movalytics.calibrations import DEFAULT_CALIBRATION, list_calibrations, load_calibration
from movalytics.validation.validate import validate
from movalytics.validation.waveforms import generate_figures as generate_waveforms

__all__ = [
    "Bundle",
    "CalibrationError",
    "DEFAULT_CALIBRATION",
    "DOFEntry",
    "JointMapping",
    "Mapping",
    "calibrate",
    "extract_clinical_angles",
    "extract_joint_positions_per_joint",
    "extract_motion_matrices_per_joint",
    "generate_waveforms",
    "list_calibrations",
    "load_mapping",
    "load_calibration",
    "run_loso",
    "save_mapping",
    "validate",
]
