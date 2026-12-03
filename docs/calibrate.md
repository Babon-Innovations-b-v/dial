# Calibration guide

How to fit a DIAL model for a different body model, a different
skeleton convention, or a different validation cohort. The shipped
`calibrations/soma_gemx_v14.json` is one such calibration (SOMA skeleton,
GEM-X estimator, OpenCap LabValidation cohort); this page is the
recipe for producing a sibling.

The workflow has three real-compute steps: get the source dataset,
run your body model on it (whatever hardware that needs), and convert
the outputs to DIAL's bundle format. The DIAL fit itself
is CPU-only and takes minutes; the upstream pipeline is where the
hardware cost lives.

If your goal is just to apply the existing `soma_gemx_v14` calibration
to your own rotation matrices, jump to the main README — no
calibration needed there. If your goal is to reproduce the paper's
numbers, [`reproduce_paper.md`](reproduce_paper.md) walks through the
same source-data flow but with GEM-X already plugged in.

## When you need a new calibration

A calibration JSON binds:

- one **body model** (SOMA, SMPL-X, MHR, Anny, OSSO, your own…),
- one **skeleton convention** (which segments exist, how they
  connect, what their rest pose looks like),
- one **validation cohort** (the marker-based reference angles used
  to fit the weights and offset).

If any of those three changes, you need a new calibration.

## Resource budget

| Step | Hardware | Disk | Wall time |
|---|---|---|---|
| 1. Get reference dataset (e.g. OpenCap LabValidation) | network | ~30 GB | 30 min – 2 h |
| 2. Run your body model on the videos | depends on the model | a few GB | depends; GEM-X is ~4–12 h on a single L4 |
| 3. Build a DIAL bundle from those outputs | CPU | ~300 MB | 10 min |
| 4. `dial calibrate` | CPU | a few KB | 5 min |
| 5. `dial loso` + `dial validate` for honest accuracy | CPU (8 cores) | a few MB | 30–60 min |

If your body model is CPU-only the whole pipeline is CPU-only. The
GPU requirement only applies if your body model is GPU-only (like
GEM-X).

## Step 1 — Get a reference cohort

You need a cohort that has both:

- **Recordings your body model can consume** (videos, IMU streams,
  depth, whatever your estimator takes).
- **Reference clinical angles** from a trusted source — typically
  marker-based motion capture passed through inverse kinematics on a
  musculoskeletal model. ISB sign conventions on the angles.

The paper uses OpenCap LabValidation from
<https://simtk.org/projects/opencap>: smartphone video + .trc markers
+ pre-computed OpenSim IK results on the LaiUhlrich2022 model. See
[`reproduce_paper.md`](reproduce_paper.md) for the download details.

DIAL does not parse OpenSim `.mot` (or Vicon, or any other IK
output) — convert your reference angles to the canonical CSV schema
below before feeding the bundle builder. OpenSim is the standard IK
tool (<https://opensim.stanford.edu/>); the LaiUhlrich2022 model used
in the paper ships with OpenCap.

**Canonical GT CSV schema.** One CSV per `(subject, sequence)` trial.
Columns:

| Column | Type | Notes |
|---|---|---|
| `subject_id`  | int   | matches your bundle layout |
| `sequence_id` | str   | e.g. `walking1` |
| `frame_idx`   | int   | 0-indexed |
| `joint`       | str   | one of `pelvis`, `trunk`, `hip_R`, `hip_L`, `knee_R`, `knee_L`, `ankle_R`, `ankle_L`, `shoulder_R`, `shoulder_L`, `elbow_R`, `elbow_L` |
| `dof`         | str   | one of `flexion`, `adduction`, `rotation` |
| `value_deg`   | float | clinical angle in degrees, ISB conventions |

The signs follow OpenSim's raw coordinates, as the LabValidation reference
stores them: trunk `flexion` is `lumbar_extension` (positive leaning back),
pelvis `flexion` is `pelvis_tilt` (negative tipping forward); every other
flexion, adduction, internal rotation and inversion reads positive.

### A synthetic cohort instead of a lab

A SOMA body carries its segments' rotations exactly, so a cohort of
generated SOMA clips (Kimodo, or anything on SOMA's rig) gives a reference
with no measurement error, in any amount and in any plane. `dial reference`
writes that reference straight from the clip:

```bash
dial reference clip/job.json --subject 101 --sequence walking_k001 --out gt/walking_k001.csv
```

The clip is in MOTOR's job format (job.json, its person's `segments` and a
`targets` .npz with `world`, frames x segments x 4 x 4, Y up). Only the
segments' rotations are read, through one fixed lookup table,
`src/dial/reference/soma_isb_joints.json`: for every joint it names the SOMA
parent and child, the fixed turn from each one's frame to its ISB anatomical
frame (Wu et al. 2002, 2005), which stands for the lab model's body frame,
and the lab model's own rotation chain for that joint, copied from its
`.osim` (LaiUhlrich2022, the OpenCap LabValidation model): the Z-X-Y
sequence of the pelvis, lumbar, hips and shoulders with the model's signs,
the knee's flexion with its coupled rotations, the ankle and subtalar hinges,
the elbow hinge. Each angle is the model coordinate that makes the chain
equal child against parent. SOMA is one rig (its joint frames at bind agree
across bodies within 0.02 degrees) and the lab model one model, so the table
is the same for every body. It was determined once from SOMA's template
body, from bony landmarks on its skin (MOTOR's landmark set,
`src/dial/reference/soma_landmarks.json`) and its joint centres:

```bash
dial isb-table soma_template.npz --osim LaiUhlrich2022.osim --out src/dial/reference/soma_isb_joints.json
``` Film each clip (SCORE's
`tools/casevideo` films it as a 30 Hz phone video from three cameras), run
the body model on the video (Step 2) and start the sequence id with its
activity. For GEM-X through SCORE (`tools/labval/on_gemx.py` writes a
`soma.npz` per video), `dial from-soma` writes the trial file
`build-bundle` reads, each 30 Hz frame numbered on the clip's clock by its
time:

```bash
dial from-soma gemx/squat_g07_side/soma.npz --rate 30 --out trials/Subject107/squat_g07_Cam2.npz
```

Its `rest_global_rots` is the lab model's neutral for every segment the table
covers (`dial.reference.lab_neutral_rest`): the pose at which every
LaiUhlrich2022 coordinate is zero, each ISB frame on the world's axes. That is
the zero of the lab model, of SCORE's MyoFullBody and of the reference alike,
so each joint's motion reads its angle with no offset; since SOMA's joint
frames are the same on every body, so is this rest. The other segments keep
the recording's own `rest` (or SOMA's template zero pose,
`src/dial/sources/soma_zero_pose_rest.json`, for an older soma.npz).
`build-bundle` turns each trial into `R_motion` with the extraction's own
step 1, so the calibration decodes the same matrices `dial extract` does.

Because the table says how SOMA's segments give the lab model's angles,
`dial calibrate --fixed-rest <trial.npz>` reads Phase 1 (which channel, which
sign) and Phase 2 (the axes: the parent's ISB axes in its SOMA frame) from it
instead of searching, takes each offset as the lab angles of that trial's
rest (0 for the neutral), and fits only Phase 3's weights
(`src/dial/calibrate/fixed.py`).
Keep LabValidation as the held-out check.

## Step 2 — Run your body model

For each trial in the cohort, produce a per-segment world-frame
rotation matrix sequence. The format `dial build-bundle` expects
is one `.npz` per `(subject, sequence, camera)` trial — the same
schema `dial extract` consumes, so a single file feeds both
flows:

```python
{
  "frame_idx":        (T,)         int   # 0-indexed frame number
  "joint_names":      (J,)         str   # segment name per index
  "global_rots":      (T, J, 3, 3) float # world-frame rotation per segment per frame
  "rest_global_rots": (J, 3, 3)    float # rest-pose world rotation per segment
}
```

If your body model emits something different, write a thin adapter
that produces these `.npz` files.

GEM-X is shipped as a vendored library (`lib/gemx/`), Apache-2.0.
The driver script `tools/run_gemx/run_gemx.py` runs GEM-X on a directory of
OpenCap videos and writes the `.npz` files in the expected layout.
Needs a CUDA GPU. See [`reproduce_paper.md`](reproduce_paper.md) for
the GEM-X path end-to-end.

## Step 3 — Build a DIAL bundle

```bash
dial build-bundle \
    --gemx-output ./my_body_model_output \
    --gt-csv-dir  ./my_gt_csvs \
    --bundle-out  ./my_bundle
```

Rotation sources accepted: `--gemx-output DIR` (per-trial `.npz`) or
`--rotations-csv-dir DIR` (per-trial CSV with `r00…r22` columns).
Reference angles always come in as CSVs in the schema above.

The bundle is three parquet files plus a README:

```
my_bundle/
├── index.parquet      # one row per (subject, sequence, camera) trial
├── rotations.parquet  # predicted R_motion per (trial, frame, joint)
├── gt_angles.parquet  # reference clinical angles per (trial, frame, joint, DOF)
└── README.md          # cohort attribution
```

### Bundle schema

**`index.parquet`** — one row per recording.

| Column | Type | Notes |
|---|---|---|
| `subject_id` | int32 | subjects are integers; OpenCap LabValidation uses `[2, 3, 4, 5, 7, 8, 9, 10, 11]`. |
| `sequence_id` | string | e.g. `walking1`, `squats1`, `sit_to_stand1`, `drop_jump1`. |
| `camera` | string | view label, e.g. `Cam1`. |
| `activity` | string | `walking`, `squats`, `sit_to_stand`, `drop_jump`. |
| `n_frames` | int32 | trial length in frames. |
| `fps` | float32 | sampling rate (100.0 for the OpenCap LabValidation bundle). |

A trial is uniquely identified by `(subject_id, sequence_id, camera)`.

**`rotations.parquet`** — predicted per-joint rotation matrices, one
row per `(trial, frame, joint)`. These are the `R_motion` matrices
your body model emits after the rest-pose correction
`R_motion = R_local · R_rest_local⁻¹` (so identity ↔ the body model's
own rest pose for that joint).

| Column | Type | Notes |
|---|---|---|
| `subject_id` | int32 | matches `index.parquet`. |
| `sequence_id` | string | matches `index.parquet`. |
| `camera` | string | matches `index.parquet`. |
| `frame_idx` | int32 | 0-indexed frame number. |
| `joint` | string | one of: `pelvis`, `trunk`, `hip_R`, `hip_L`, `knee_R`, `knee_L`, `ankle_R`, `ankle_L`, `shoulder_R`, `shoulder_L`, `elbow_R`, `elbow_L`. |
| `r00, r01, r02, r10, r11, r12, r20, r21, r22` | float32 | row-major entries of the 3×3 rotation matrix. |

NaN entries from body-model dropouts are preserved (frames are not
interpolated or filled).

**`gt_angles.parquet`** — reference clinical angles, one row per
`(trial, frame, joint, dof)`.

| Column | Type | Notes |
|---|---|---|
| `subject_id` | int32 | matches `index.parquet`. |
| `sequence_id` | string | matches `index.parquet`. |
| `frame_idx` | int32 | 0-indexed. |
| `joint` | string | same vocabulary as `rotations.parquet`. |
| `dof` | string | `flexion`, `adduction`, or `rotation`. |
| `value_deg` | float32 | clinical angle in degrees, ISB conventions. |

Reference angles are not camera-dependent (they come from marker-
based motion capture), so there is no `camera` column. The loader
joins on `(subject_id, sequence_id, frame_idx, joint, dof)`.

The `dial.bundle.Bundle` loader wraps these files with a typed
interface; you rarely need to touch parquet directly.

## Step 4 — Run the three-phase fit

```bash
dial calibrate my_bundle/ --output my_calibration.json
```

Three phases (paper §2.3), all run in this single command:

- **Phase 1 — axis ordering, component index, per-side sign.**
  For every joint, exhaustive search over six axis orderings, six
  (flexion, rotation, adduction) → (idx 0, 1, 2) permutations, and
  bilateral sign combinations. Picks the configuration that maximises
  per-joint summed Pearson r against the reference.

- **Phase 2 — axis refinement.**
  L-BFGS-B refines the three rotation axes per joint base from their
  Phase 1 starting orientation, capped at ~57° tilt. Bilateral joints
  share one axis triplet across L/R; their per-side sign distinguishes
  the sides.

- **Phase 3 — weights and offset.**
  Per (joint base, clinical DOF), ordinary least squares fits the
  three projection weights `(w₁, w₂, w₃)` and offset `δ` against the
  reference. The offset is locked to its documented geometric value
  for joints whose rest pose nearly coincides with the clinical
  neutral (knee, elbow, ankle); learned alongside the weights
  otherwise (hip, shoulder, trunk, pelvis).

CPU-only. Wall time on the OpenCap-sized cohort: ~5 minutes.

## Step 5 — Validate honestly with LOSO

```bash
dial loso     my_bundle/ --output my_loso.json
dial validate my_bundle/ my_loso.json --output my_validation_tables.json
```

The first command runs `calibrate --held-out N` for each subject in
parallel; the second pools held-out per-DOF metrics under the matched
envelope (Cam1, non-jumping). This is the apples-to-apples comparison
against the paper's 4.50° / 3.11° / r 0.695 headline numbers.

Use the LOSO output for any claim you publish; the whole-cohort fit
from Step 4 is what ships in `calibrations/`.

## Step 6 — Save the JSON to the registry

If the calibration is reusable, drop it into `calibrations/` so it's
discoverable via `list_calibrations()`:

```bash
mv my_calibration.json calibrations/<skeleton>_<estimator>_v1.json
```

Convention for short names: `<skeleton>_<estimator>_<version>`, all
lowercase snake_case. For example: `soma_gemx_v14`, `smpl_wham_v1`,
`mhr_sam3d_v1`, `anny_pbl_v1`. The version bump is yours: bump on
any fit-changing modification (cohort change, body-model update,
calibration-procedure tweak).

Verify it lands in the registry:

```bash
dial list-calibrations
```

If you want it shipped with future DIAL releases, open a pull
request with:

- the JSON in `calibrations/`,
- a row in `calibrations/README.md`'s registered-calibrations table,
- your `my_loso.json` + `my_validation_tables.json` numbers as evidence,
- a short note in the PR body on the cohort and body-model versions
  used.

## Schema reference

Each calibration JSON conforms to this schema (full type definitions in
[`src/dial/mapping.py`](../src/dial/mapping.py)):

```jsonc
{
  "method": "dial-v1",           // schema version tag
  "fit_source": "bundle my_bundle …",  // human-readable description
  "fit_date": "YYYY-MM-DD",
  "joints": {
    "hip_R": {
      "order": "xyz",                  // axis ordering picked in Phase 1
      "lock_threshold": 0.05,
      "axes": [                        // three unit vectors, refined in Phase 2
        [0.996, -0.076, -0.045],
        [0.004,  1.000,  0.019],
        [-0.007, 0.043,  0.999]
      ],
      "dofs": [
        {
          "name": "rotation",
          "component_index": 0,
          "sign": +1,
          "offset": 4.275,             // Phase 3 (or documented constant)
          "weights": [0.400, -0.011, 0.006],
          "informational": false,
          "fit_r": 0.346
        },
        { "name": "adduction", … },
        { "name": "flexion",   … }
      ]
    },
    "hip_L": { … },
    "knee_R": {
      "dofs": [
        { "name": "_off_axis_0", "component_index": 0, "sign": +1,
          "offset": 0.0, "informational": true },
        { "name": "_off_axis_1", "component_index": 1, "sign": +1,
          "offset": 0.0, "informational": true },
        { "name": "flexion",     "component_index": 2, "sign": +1,
          "offset": 2.066, "weights": [0.532, -1.466, 0.151],
          "informational": false }
      ]
    },
    "pelvis": {
      "dofs": [
        { "name": "flexion", … },
        { "name": "rotation", "source": "com_yaw", "informational": true,
          "component_index": 1, "sign": -1, "offset": 0.168 },
        { "name": "adduction", … }
      ]
    }
  }
}
```

Key constraints (enforced by `JointMapping.__post_init__`):

- `order` is one of the six Tait-Bryan strings (`xyz`, `xzy`, `yxz`,
  `yzx`, `zxy`, `zyx`).
- Exactly three `dofs` per joint, one per component index 0/1/2.
- `axes` (when present) is three unit vectors.
- `sign` is `+1` or `-1`.
- `scale` (legacy) sits in `(0.1, 10.0)`.
- `weights` (when present) is a 3-tuple with norm in `(1e-6, 50)`.

## Tips and gotchas

- **Frame alignment.** Predicted and reference are intersected by
  `frame_idx` before fitting; both should refer to the same absolute
  mocap time base. Per-trial trigger jitter is absorbed by an
  internal knee-anchor lag fit during Phase 1 — you don't need to
  pre-align beyond `frame_idx`.
- **Bilateral sharing.** Bilateral joints (hip, knee, ankle, shoulder,
  elbow) share one set of axes and one set of weights + offset across
  L/R, with the per-side sign distinguishing them. The Phase 3 fit
  pools L+R trials into a single OLS.
- **Pelvis transverse rotation.** This DOF is sourced from a COM-yaw
  surrogate, not the Phase 2 decomposition (paper §2.2). The
  calibration JSON has `source: "com_yaw"` on that DOF; you don't
  have to fit it.
- **Out-of-plane rotation channels.** Internal/external rotation at
  the hip and shoulder, ankle inversion/eversion, and trunk lateral
  bend correlate weakly with the reference under monocular pose
  estimation. Expect lower r values there; that's depth ambiguity in
  the input, not a calibration failure.
- **Validation envelope.** The paper's matched envelope (Table 1) is Cam1 +
  non-jumping; Table 2 pools all cameras per activity. Your own bundle's camera
  labels can be anything; `validate --matched-camera` selects the Table 1 view
  by string equality (default `Cam1`).
