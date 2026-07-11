# Attributions

This repository combines original work by Babon Innovations B.V.
with third-party components. Each retains its original licence.

## Babon-authored components

Released under the **PolyForm Noncommercial License 1.0.0** (see
`LICENSE`):

- `src/movalytics/` — Calibration, extraction, validation pipeline.
- `calibrations/` — Production calibration table for the SOMA skeleton
  convention with the GEM-X estimator.
- `tools/`, `docs/` — Driver scripts, end-to-end test, and
  documentation.

The extraction procedure is the subject of a pending patent
application (P62056409NL, filed 9 April 2026). The patent grant in
the PolyForm Noncommercial license covers the procedure for the same
noncommercial scope as the copyright grant. Commercial use of the
procedure requires a separate written license from Babon Innovations
B.V. — contact licensing@babon.eu.

## Third-party components

### GEM-X (`lib/gemx/`)

Author: Li et al., as part of the GENMO framework (ICCV 2025).
Upstream: <https://github.com/jiamanli/GENMO> (GEM-X is the SOMA-variant
inference tool released with GENMO).
Licence: Apache License 2.0 — see `lib/gemx/LICENSE`.

Vendored here for convenience. Model weights are not included in the
repository; fetch them via `python tools/fetch_weights/fetch_weights.py`. Any
modifications we have made are listed in `lib/gemx/CHANGES.md` (when
present).

### Reference standard

Validation in the accompanying paper uses OpenSim inverse kinematics
on the LaiUhlrich2022 musculoskeletal model, applied to the OpenCap
LabValidation cohort. The cohort is publicly available at
<https://simtk.org/projects/opencap>. OpenSim and OpenCap are not
redistributed in this repository.
