"""DIAL — clinical-angle extraction from parametric body models.

Public API:

  from dial import (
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

  dial.bundle      — `Bundle.open(path)`; trials, rotations, GT.
  dial.mapping     — `Mapping`, `JointMapping`, `DOFEntry`, IO.
  dial.signals     — per-trial signal primitives (lag, filter, spike, metrics).
  dial.kinematics  — extraction (rotations → clinical angles).
  dial.calibrate   — three-phase calibration fit.
  dial.loso        — LOSO orchestrator.
  dial.validate    — matched-envelope aggregator (Table 1).
  dial.waveforms   — Appendix B figures.

Most callers want `Bundle` + `calibrate` + `extract_clinical_angles`.
"""
from dial.validation.bundle import Bundle
from dial.calibrate import CalibrationError, calibrate
from dial.kinematics import (
    extract_clinical_angles,
    extract_joint_positions_per_joint,
    extract_motion_matrices_per_joint,
)
from dial.validation.loso import run as run_loso
from dial.mapping import (
    DOFEntry,
    JointMapping,
    Mapping,
    load_mapping,
    save_mapping,
)
from dial.calibrations import DEFAULT_CALIBRATION, list_calibrations, load_calibration
from dial.validation.validate import validate
from dial.validation.waveforms import generate_figures as generate_waveforms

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
