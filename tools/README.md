# tools/

External workflow scripts. Each subdirectory is one self-contained
tool: a single entry-point script, plus its fixtures or supporting
files.

| Directory | Entry point | Job | Hardware |
|---|---|---|---|
| `run_gemx/`         | `run_gemx.py`         | Drive GEM-X on a directory of videos → per-trial rotation `.npz` (the same schema `dial extract` and `dial build-bundle` consume). | **CUDA GPU** |
| `fetch_weights/`    | `fetch_weights.py`    | Pull GEM-X model weights (~12 GB) from `huggingface.co/nvidia/GEM-X` into `lib/gemx/weights/`. | network |
| `fetch_bundle/`     | `fetch_bundle.py`     | Download the Appendix C validation bundle (SAM 3D Body / MHR, ~385 MB) from the GitHub release, so `dial validate` reproduces Appendix C without the non-public SAM 3D Body engine. | network |
| `reproduce_paper/`  | `reproduce_paper.py`  | One-shot end-to-end paper-reproduction orchestrator: run_gemx → build-bundle → loso → validate → waveforms. Skip-if-exists per step. | mixed |
| `test_e2e/`         | `test_e2e.py`         | One-video smoke test — video → GEM-X → `dial extract` → diff vs `expected/*.csv`, which ships empty: generate once with `--regenerate-expected`. The authoritative accuracy check is the cohort-level `dial validate`, not this. | **CUDA GPU** |
| `test_reference/`   | `test_reference.py`   | CPU test that `dial reference` reads the ISB joint angle a body was moved through, with the clinical sign, for every joint and DOF. | CPU |
| `test_from_soma/`   | `test_from_soma.py`   | CPU test that `dial from-soma` turns a GEM-X SOMA body into the trial file `build-bundle` reads, rotations unchanged and frames on the reference's clock. | CPU |
| `test_fixed/`       | `test_fixed.py`       | CPU test that the table-read calibration (`dial calibrate --fixed-rest`) reads back the lab coordinates a SOMA body was posed at, with no offset and no fit. | CPU |
| `test_validation/`  | `test_validate.py`    | Fast CPU regression test that `dial validate` runs end-to-end on a small bundle and returns the expected table shape. | CPU |
| `matched_envelope/` | `matched_envelope.py` | Render the paper's main-text Figure 1 (15-DOF non-jumping matched-envelope waveforms, Cam1, `soma_gemx_v14`) from a validation bundle. | CPU |

`tools/` is the script layer. Library code — `extract_clinical_angles`,
`Bundle`, calibration, validation, the `dial` CLI — lives in
`src/dial/`. Tools may import from the library; the library does
not import from `tools/`.

## Install prerequisites

See the top-level [README](../README.md) — `tools/` needs the full
body-model install (Python 3.10 venv, CUDA-matched torch, SOMA-X +
sam-3d-body submodules, `bash lib/gemx/scripts/install_env.sh`). On
WSL2 also set `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH` so
NVIDIA Warp can find libcuda.

## End-to-end flow

```
        opencap_LabValidation/      ← download from simtk.org (manual)
                │  videos
                ▼
   python tools/run_gemx/run_gemx.py             ← CUDA + GEM-X weights
                │  per-trial .npz with rotation matrices
                ▼
   dial build-bundle                       ← CPU
                │  index/rotations/gt_angles.parquet
                ▼
   dial loso → validate → waveforms
```

Or in one shot:

```bash
python tools/reproduce_paper/reproduce_paper.py \
    --opencap-root ./opencap_LabValidation \
    --gt-csv-dir ./opencap_gt_csvs
```

OpenCap LabValidation itself is not scripted — it requires free
registration at <https://simtk.org/projects/opencap>. The dataset is
CC BY-NC 4.0 (© Stanford NMBL); cite Uhlrich et al., 2023 when used.

## `run_gemx/`

```bash
python tools/run_gemx/run_gemx.py \
    --opencap-root ./opencap_LabValidation \
    --weights-dir  ./lib/gemx/weights \
    --output-dir   ./gemx_output \
    [--cameras Cam1] \
    [--subjects 2,3,4,5,7,8,9,10,11] \
    [--exclude-activities drop_jump]
```

Iterates `<root>/subject{N}/[Session*/]Videos/Cam*/InputMedia/
<seq>/<seq>_syncdWithMocap.{avi,mp4}` (the real OpenCap
LabValidation distribution layout; `_sync.mp4` is also accepted for
transcoded fixtures). Invokes GEM-X's `demo_soma.py` per video and
post-processes its tensor output to one `.npz` per trial:

```python
{
  "frame_idx":        (T,)         int
  "joint_names":      (J,)         str
  "global_rots":      (T, J, 3, 3) float    # world-frame segment rotations
  "rest_global_rots": (J, 3, 3)    float    # rest-pose world rotations
}
```

The same schema feeds both `dial extract` (Use Case A) and
`dial build-bundle` (paper-reproduction flow) directly — no
conversion step.

Hardware: NVIDIA GPU with ≥ 12 GB VRAM. Wall time: 30–60 s per video
on an L4 → 4–12 hours for the full 9-subject × 22-sequence ×
5-camera sweep. Restrict cameras / activities for a faster matched-
envelope-only run.

## `fetch_weights/`

```bash
python tools/fetch_weights/fetch_weights.py
```

Pulls `gem_soma.ckpt`, `mhr_model.pt`, `vitpose.pth`, `sam3d_body.ckpt`
(and optionally `gem_smpl.ckpt`) from `huggingface.co/nvidia/GEM-X`
into `lib/gemx/weights/`. We don't host. The NVIDIA Open Model
License governs use of the weights.

## `reproduce_paper/`

```bash
python tools/reproduce_paper/reproduce_paper.py \
    --opencap-root ./opencap_LabValidation \
    --gt-csv-dir   ./opencap_gt_csvs \
    [--workdir     ./_reproduce] \
    [--camera      Cam1] \
    [--matched-envelope-only]
```

Pre-flight checks the OpenCap root and GEM-X weights, then runs
GEM-X → build-bundle → loso → validate → waveforms in sequence,
skipping any step whose output is already on disk. The full
walkthrough with per-step hardware / disk / time budgets is in
[`docs/reproduce_paper.md`](../docs/reproduce_paper.md).

## `test_e2e/`

```bash
python tools/test_e2e/test_e2e.py
python tools/test_e2e/test_e2e.py --video /path/to/walking.mp4
python tools/test_e2e/test_e2e.py --regenerate-expected
```

One-video regression: drives GEM-X on `test_e2e/walking.mp4`, runs
`dial extract`, diffs the per-joint CSVs against the checked-
in `test_e2e/expected/*.csv` at 1e-3° tolerance.

The fixture video is not committed (16 MB). Set the env var
`DIAL_E2E_VIDEO_GDRIVE_ID` to its Google Drive file id and
the test will download it via gdown on first run, or pass
`--video PATH` to use a local copy.

## What's NOT here

- No pre-cooked validation bundle download. Source data lives at
  simtk.org; we don't redistribute.
- No OpenSim / Vicon / `.mot` parsers. Convert your reference angles
  to the canonical CSV schema upstream (see
  [`../docs/calibrate.md`](../docs/calibrate.md)). This keeps
  DIAL out of the IK-format business.
