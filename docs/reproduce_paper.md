# Reproducing the paper from source data

This walkthrough reproduces every numeric result and figure in the
paper from a local clone of this repository, by going to the original
source: download the OpenCap LabValidation dataset from simtk.org,
run the GEM-X body model on the videos, build a local data bundle,
then run the Movalytics validation pipeline.

We don't host pre-processed data. The honest end-to-end flow needs
real compute: a CUDA GPU to run GEM-X, ~50 GB of disk for the OpenCap
dataset plus model weights, and several hours of wall time. If you
already have rotation matrices from a body model and just want
clinical angles, see the main README — no GPU required there.

## What you'll reproduce

| Artifact | Output of |
|---|---|
| **Table 1** — per-DOF held-out MAE_raw / MAE_centred / r (matched envelope: Cam1, non-jumping) | `movalytics validate` |
| **Table 2** — per-DOF × per-activity MAE / RMSE / r (all 5 cameras pooled) | `movalytics validate` (same run) |
| **Appendix A** — calibration table                              | `movalytics calibrate` (whole-cohort fit) |
| **Appendix B** — per-DOF cycle-aligned waveform figures         | `movalytics waveforms` |

A single `movalytics validate` run emits **both** tables from one pass: Table 1
is the Cam1 + non-jumping slice, Table 2 the all-camera per-activity breakdown.
Both use the same pooled-flexion per-trial lag, so the matched cells reconcile
with the 4.50° headline. Pearson r is flagged unreliable (daggered, greyed in
the paper) wherever a channel's ground-truth range of motion is below 15°.

## Resource budget

| Step | Hardware | Disk | Wall time |
|---|---|---|---|
| 1. Download OpenCap LabValidation | network | ~30 GB | 30 min – 2 h |
| 2. Download GEM-X weights         | network | ~12 GB | 10 min – 1 h |
| 3. Run GEM-X on videos            | **CUDA GPU** | ~5 GB (rotations) | 4–12 h on a single L4 |
| 4. Build the bundle               | CPU       | ~300 MB | 10 min |
| 5. LOSO (`movalytics loso`)        | CPU (8 cores) | a few MB | 30–60 min |
| 6. Validate (`movalytics validate`)| CPU       | a few KB | 5–10 min |
| 7. Waveforms (`movalytics waveforms`)| CPU     | ~20 MB (PNGs) | 5–10 min |

**Total**: ~50 GB peak disk, GPU + CPU time on the order of half a
day if you've never run the pipeline before, faster on subsequent
runs.

## Step 1 — Download the OpenCap LabValidation dataset

The OpenCap LabValidation cohort is the validation dataset Uhlrich
et al. used in their PLOS Comp Biol 2023 paper. It's hosted at:

  <https://simtk.org/projects/opencap>

Look for the "LabValidation" dataset. Registration on simtk.org is
free. After download you should have a tree like:

```
opencap_LabValidation/
├── subject2/
│   └── Session0/
│       ├── MarkerData/                  # .trc marker files
│       ├── OpenSimData/Mocap/IK/        # .mot files (OpenSim IK results)
│       └── Videos/
│           ├── Cam0/InputMedia/DJ1/DJ1_syncdWithMocap.avi
│           ├── Cam1/InputMedia/DJ1/DJ1_syncdWithMocap.avi
│           └── ...                       # Cam2, Cam3, Cam4
├── subject3/
│   └── Session0/...
└── subject11/
```

Nine subjects (2, 3, 4, 5, 7, 8, 9, 10, 11). Subject 6 is present in
the dataset with complete marker-based ground truth, but that
participant chose not to release their video publicly, so no
video-based method can be scored against them; nine is the ceiling
on the public release. Each subject has multiple trials of walking,
squats, sit-to-stand, drop jumps across five camera views. **~30 GB
on disk** after unpacking. Note: directories are lowercase
`subject{N}`; cameras are `Cam0`–`Cam4` (0-indexed).

The `.mot` files in `OpenSimData/Mocap/IK/` are the OpenSim IK
results we use as the clinical-angle reference (after you convert
them to the canonical CSV schema in Step 4). The
`_syncdWithMocap.avi` videos — synchronised to the mocap hand-clap
event — are what GEM-X consumes.

License: the OpenCap LabValidation cohort is CC BY-NC 4.0
(© Stanford NMBL). Cite Uhlrich et al., 2023 in any publication that
uses these data.

## Step 2 — Install GEM-X and download weights

GEM-X is vendored under `lib/gemx/` but ships without weights or
third-party submodules. Full install per README's "For the full
path" section — `uv venv .venv --python 3.10`, install torch on the
matching CUDA index, clone the soma + sam-3d-body submodules into
`lib/gemx/third_party/`, run `lib/gemx/scripts/install_env.sh`, and
on WSL2 set `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`.

Then pull the GEM-X model weights (~12 GB) from upstream:

```bash
python tools/fetch_weights/fetch_weights.py
```

The script unpacks weights into `lib/gemx/weights/`:

| File             | Size    | Required for |
|---|---|---|
| `gem_soma.ckpt`  | 517 MB  | SOMA-skeleton inference |
| `mhr_model.pt`   | 664 MB  | MHR body-model decoder  |
| `vitpose.pth`    | 3.2 GB  | 2D pose backbone        |
| `sam3d_body.ckpt`| 2.0 GB  | 3D body backbone        |
| `gem_smpl.ckpt`  | 5.2 GB  | optional (SMPL output)  |

The default `soma_gemx_v14` calibration only needs SOMA-skeleton
weights; you can skip `gem_smpl.ckpt`.

## Step 3 — Run GEM-X on the OpenCap videos

This is the GPU-heavy step. GEM-X runs per video; one trial
typically takes 30–60 s on an NVIDIA L4. With 9 subjects × ~22
sequences × 5 cameras = ~990 trials, the full sweep is 4–12 hours
of GPU time.

```bash
python tools/run_gemx/run_gemx.py \
    --opencap-root ./opencap_LabValidation \
    --weights-dir  ./lib/gemx/weights \
    --output-dir   ./gemx_output \
    --cameras      Cam1                  # restrict for a faster matched-envelope-only run
```

Per trial the script writes `gemx_output/Subject{N}/{sequence}_{Cam}.npz`
with arrays `frame_idx`, `joint_names`, `global_rots` (the per-frame
`(J, 3, 3)` world-frame rotation matrix tensor), and `rest_global_rots`
(identity `(J, 3, 3)` matrices that match the world-frame fitting
convention `soma_gemx_v14` uses). The same `.npz` feeds both
`movalytics extract` and `movalytics build-bundle`.

**Hardware**: NVIDIA GPU with ≥ 12 GB VRAM (L4, A10G, RTX 3080+,
A100). No multi-GPU support; parallelism is per-process.

If you only care about Table 1 (the matched envelope is Cam1 + non-
jumping), pass `--cameras Cam1` and `--exclude-activities drop_jump`
to cut runtime by ~6×.

**This shortcut does not reproduce the headline 4.50°.** The published
calibration is fit across all five cameras and all four activities (720
trials); the shipped table records `cohort all = 720 trials`. Fitting on
the Cam1 non-jumping slice alone trains on roughly 80 trials per fold
instead of 640, which yields a camera-specialised calibration that scores
about **4.32°** on Cam1 — better than the published figure, because it is
tuned to the one camera it is then scored on. Use the shortcut to check
that the pipeline runs end to end; use the full corpus to reproduce the
paper.

## Step 4 — Build the validation bundle

Convert OpenCap's `.mot` IK results into the canonical GT CSV schema
([`calibrate.md`](calibrate.md)) first — Movalytics doesn't parse
OpenSim. A short pandas-based converter is enough; one CSV per
`(subject, sequence)` with columns `subject_id, sequence_id,
frame_idx, joint, dof, value_deg`. Drop them in a directory.

Then run:

```bash
movalytics build-bundle \
    --gemx-output ./gemx_output \
    --gt-csv-dir  ./opencap_gt_csvs \
    --bundle-out  ./validation_data
```

Output:

```
validation_data/
├── index.parquet      # trials
├── rotations.parquet  # per-segment R_motion per (trial, frame, joint)
├── gt_angles.parquet  # reference angles per (trial, frame, joint, DOF)
└── README.md          # cohort attribution
```

Schema documented in [`calibrate.md`](calibrate.md). Sizes: ~300 MB
on disk total.

## Step 5 — Run the LOSO orchestrator

One calibration per held-out subject (9 folds), aggregated into a
single report.

```bash
movalytics loso ./validation_data --output loso_report.json
```

Per fold the orchestrator:

1. Excludes subject *N* from the calibration.
2. Runs the three-phase fit on the other eight subjects:
   - **Phase 1** — axis ordering, component index, and per-side sign.
   - **Phase 2** — refine the three rotation axes per joint base via
     L-BFGS-B on tangent-plane perturbations.
   - **Phase 3** — weights and offset per (joint, clinical joint
     angle). The offset is locked to its geometric value for joints
     whose rest pose is close to the clinical neutral.
3. Applies the fitted mapping to subject *N* and records per-DOF
   r / RMSE / bias.

Wall time on an 8-core laptop: 30–60 minutes. Tune with `--workers`.

Output structure:

```jsonc
{
  "loso_summary": {
    "subjects": [2, 3, 4, 5, 7, 8, 9, 10, 11],
    "n_folds": 9,
    "total_r_held_mean": 15.341,
    "total_r_held_sd":   1.289,
    "fit_totals": { "r_fit_mean": 15.629, "r_fit_sd": 0.165 },
    "per_dof": { "knee_R/flexion": { "r_mean": 0.972, ... }, ... }
  },
  "folds": {
    "2": { full calibration payload for the fold where subject 2 was held out },
    "3": { ... },
    ...
  }
}
```

`folds.<subject>` is what `movalytics validate` reads next;
`loso_summary` is informational.

## Step 6 — Reproduce Tables 1 and 2

One `validate` run emits both tables from a single pass over all cameras:

- **Table 1** — the matched envelope: a single oblique camera (Cam1) and
  non-jumping activities, the apples-to-apples comparison set against OpenCap
  Monocular.
- **Table 2** — all five cameras pooled, broken out per activity.

```bash
movalytics validate ./validation_data loso_report.json \
    --output validation_tables.json
```

(`--matched-camera` defaults to `Cam1`; Table 2 always pools all cameras.)

Per-trial pipeline:

1. Apply each fold's calibration to its held-out subject's trials.
2. 6 Hz low-pass filter on predicted + reference.
3. Fit one pooled lag per trial across the sync DOFs (bilateral knee,
   hip, ankle flexion) — paper §2.4. The **same** lag feeds both tables, so
   Table 2's matched cells reconcile with the Table 1 headline.
4. Mask predicted frames whose raw value deviates from its smoothed
   version by > 8°.
5. Compute per-trial MAE / cMAE / RMSE / cRMSE / r under the lag,
   on the kept frames (centred metrics remove each trial's own bias).
6. Pool across the cohort with sample-weighted aggregation; report the
   ground-truth range of motion per channel.

Pearson r is daggered (greyed in the paper) where a channel's GT range of
motion is below 15° — small-signal channels where the correlation is
statistically unreliable; their MAE/RMSE are unaffected.

On a full-corpus run (all five cameras, all four activities), console
output ends with the 15-DOF OpenCap-matched mean (**4.50° MAE / 3.11°
cMAE / r 0.695**) and the 25-DOF all-extracted mean (**5.47° / 3.35° /
0.63**). These are the headline numbers in §3.5 of the paper. A run
restricted to the Cam1 non-jumping slice will not print them; see the
note in Step 3.

## Step 7 — Reproduce Appendix B (per-DOF waveform figures)

```bash
movalytics waveforms ./validation_data \
    --camera Cam1 \
    --output-dir waveforms/
```

Produces one PNG per activity:

- `waveforms_walking.png`
- `waveforms_squats.png`
- `waveforms_sit_to_stand.png`
- `waveforms_drop_jump.png`

Each figure is a 5×5 grid of subplots, one per DOF, with the
predicted curve (orange) over the reference curve (black), mean ± SD
across cycles. Per-subplot pooled r / MAE / cMAE in the title.

Cycle detection uses peaks on the reference knee_R flexion signal
with activity-specific prominence; trials too short for two peaks
(common for single-stride walking clips) fall back to a single
whole-trial cycle. Drop-jump trials are time-normalised over trial
duration because they're not cyclic.

## Optional — refit the production calibration

The bundled `calibrations/soma_gemx_v14.json` is the production table from
the paper, fit on the full cohort. To re-fit:

```bash
movalytics calibrate ./validation_data --output my_calibration.json
```

Without `--held-out`, this fits on all nine subjects and is the
in-sample calibration. Use the LOSO output (Step 5) for honest
held-out reporting; the whole-cohort fit is what ships in `calibrations/`.

## Determinism

Given the same bundle, the LOSO + validate + waveforms pipeline is
deterministic: rotations are SO(3)-projected before decomposition,
the lag search is exhaustive within its window, and the Phase 2
optimiser starts from a fixed Phase 1 initialisation. Re-running
Step 5 on the same bundle should reproduce `loso_report.json`
byte-for-byte, modulo the wall-clock `fit_date` field.

GEM-X itself is deterministic given identical inputs and identical
CUDA driver / cuDNN versions; small numerical drift across GPU
generations is expected and absorbed by the SO(3) projection in the
bundle reader.

## Validating on your own body model

To validate a different estimator (SMPL-X, MHR, Anny, your own…) on
the OpenCap cohort, replace Step 3 with your estimator's inference
pipeline. Its output must be convertible to the rotation-matrix
format `movalytics build-bundle` expects (`gemx_output/Subject{N}/
{sequence}_{Cam}.npz` with `frame_idx`, `joint_names`, `global_rots`
`(T, J, 3, 3)`, and `rest_global_rots` `(J, 3, 3)`). Then run Steps
4 onward as
above with `movalytics calibrate` to produce a new calibration JSON. See
[`calibrate.md`](calibrate.md) for the calibration workflow.

## SAM 3D Body / MHR (paper Appendix C)

The paper's second body model is SAM 3D Body with the MHR skeleton. Its
calibration table ships here as `calibrations/mhr_sam3dbody_v1.json`, and the
clinical-angle extraction is identical to the GEM-X path — only the calibration
changes.

Unlike GEM-X, the SAM 3D Body estimator is **not** vendored in this release.
The paper's Appendix C numbers come from a real-time C++/TensorRT build of
SAM 3D Body with its own model weights, under Meta's SAM license, which is a
separate distribution from this repository. So Appendix C cannot be reproduced
from raw video the way the GEM-X path can. The reproducible unit is the
**rotation-matrix bundle** SAM 3D Body produced, plus the shipped calibration.

That bundle (batch `sam3dbody-v1`: 9 subjects, 5 cameras, 720 trials, ~385 MB)
is a GitHub release asset, not a committed file, so a clone stays small. Fetch
it and reproduce:

```bash
python tools/fetch_bundle/fetch_bundle.py --out ./appendix_c_bundle
movalytics loso     ./appendix_c_bundle --output loso_c.json
movalytics validate ./appendix_c_bundle loso_c.json --matched-camera Cam1
```

This reproduces the Appendix C SAM 3D Body / MHR headline: matched-15
**MAE 4.66° / cMAE 3.46° / r 0.615** (subject-bootstrap 95% CI 4.37–5.19°),
statistically indistinguishable from GEM-X's 4.50°. The GEM-X block reproduces
the same way from its own bundle; both use `movalytics validate` on a bundle,
so no GPU or body model is needed for this step.
