# Attributions

This repository combines original work by Babon Innovations B.V.
with third-party components. Each retains its original licence.

## Babon-authored components

Released under the **Babon Noncommercial Research License 1.0** (see
`LICENSE`):

- `src/dial/` — Calibration, extraction, validation pipeline.
- `calibrations/` — The two calibration tables from the paper:
  `soma_gemx_v14` (SOMA skeleton with the GEM-X estimator, paper
  Appendix A) and `mhr_sam3dbody_v1` (MHR skeleton with the SAM 3D Body
  estimator, paper Appendix C). The tables are our fitted parameters;
  the estimators they name are third-party (see below).
- `tools/`, `docs/` — Driver scripts, end-to-end test, and
  documentation.

The extraction procedure is the subject of a pending patent
application (Netherlands application no. 4001444, Babon reference
P62056409NL, filed 9 April 2026). The patent grant in the license
reaches exactly as far as the copyright grant: personal use and
non-commercial academic research, and no further. All other patent
rights are expressly reserved. Commercial use and clinical use of the
procedure require a separate written license from Babon Innovations
B.V. Contact support@babon.eu.

## Third-party components

### GEM-X (`lib/gemx/`)

Author: NVIDIA.
Upstream: <https://github.com/NVIDIA/GEM-X>. The SOMA body model it uses
is cloned from <https://github.com/NVlabs/SOMA-X> during install.
Licence: Apache License 2.0 (code) — see `lib/gemx/LICENSE`. Model
weights are fetched from <https://huggingface.co/nvidia/GEM-X> under the
NVIDIA Open Model License (see the Model weights section below).

Vendored here for convenience. Any modifications we have made are listed
in `lib/gemx/CHANGES.md` (when present).

### MOTOR's landmark set (`src/dial/reference/soma_landmarks.json`)

Author: Babon Innovations B.V.
Upstream: <https://github.com/Babon-Innovations-b-v/motor>,
`motor/landmarks/_table.py`. Licence: MIT. The rows are triangle indices and
barycentric weights on SOMA's LOD-low mesh; no SOMA-X file is included.

### Model weights

No model weights are included in this repository. `tools/fetch_weights`
downloads them from the upstream NVIDIA repository
(<https://huggingface.co/nvidia/GEM-X>), which hosts the GEM-X, SAM 3D
Body (`sam3d_body.ckpt`, `mhr_model.pt`), and ViTPose (`vitpose.pth`)
weights together. We do not host or redistribute any of them. The NVIDIA
Open Model License applies to the GEM-X weights; the SAM 3D Body weights
are covered by Meta's SAM License (see below); ViTPose is Apache 2.0.

### SAM 3D Body (Meta)

The paper's second body model, used to produce the Appendix C result and
the `mhr_sam3dbody_v1` calibration.

Upstream: <https://github.com/facebookresearch/sam-3d-body>. The full
reproduction path clones it (see the README install step); it is not
vendored or redistributed here.
Licence: **SAM License** (Meta Platforms, dated 19 November 2025).

Required attribution, per that licence:

> DIAL uses SAM 3D Body by Meta Platforms, licensed under the SAM License.

### Fast-SAM-3D-Body (real-time C++ engine)

Author: Ammar Qammaz (AmmarkoV).
Upstream: <https://github.com/AmmarkoV/Fast-SAM-3D-Body>.
Licence: MIT.

The real-time C++/TensorRT engine that runs SAM 3D Body. The Appendix C
numbers were produced with it. It is not included here; the reproduction
path ships a precomputed validation bundle instead (`tools/fetch_bundle`),
so you can reproduce Appendix C without the engine.

### Reference standard

Validation in the accompanying paper uses OpenSim inverse kinematics
on the LaiUhlrich2022 musculoskeletal model, applied to the OpenCap
LabValidation cohort. The cohort is publicly available at
<https://simtk.org/projects/opencap>. OpenSim and OpenCap are not
redistributed in this repository.
