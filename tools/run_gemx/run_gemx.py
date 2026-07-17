"""Drive GEM-X on a directory of videos, emit one `.npz` per trial.

Walks the input directory looking for subject/camera/sequence
subdirectories, runs GEM-X's `demo_soma.py` per video, and post-
processes the result into the `.npz` schema `movalytics extract` and
`movalytics build-bundle` both consume:

    <output-dir>/Subject{N}/{sequence}_{Cam}.npz
        frame_idx:        (T,)         int
        joint_names:      (J,)         str
        global_rots:      (T, J, 3, 3) float32   # world-frame segment rotations per frame
        rest_global_rots: (J, 3, 3)    float32   # world-frame segment rotations at rest

Expected input layout:

    <root>/subject{N}/[Session*/]Videos/Cam*/InputMedia/
        <sequence>/<sequence>_syncdWithMocap.{avi,mp4}

The `Session*/` middle path is optional. Filename matching also
accepts `_sync.mp4` / `_sync.avi` to support fixtures whose videos
were transcoded or hand-renamed. The canonical example is the
OpenCap LabValidation cohort (5 cameras × ~22 sequences × 9 subjects
= ~990 trials) but any directory tree in the same shape works.

Requirements
------------
- A CUDA GPU with ≥ 12 GB VRAM.
- GEM-X weights downloaded to `lib/gemx/weights/` (run
  `python tools/fetch_weights/fetch_weights.py` first).
- Python deps from `lib/gemx/` installed (torch, hydra-core, opencv,
  pyopengl, etc. — see `lib/gemx/scripts/install_env.sh`).

Wall time: 30–60 seconds per video on an L4. The full 9-subject
OpenCap LabValidation sweep takes 4–12 hours. Restrict cameras /
activities with the flags below to make a shorter run.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


GEMX_DEMO = (
    Path(__file__).resolve().parents[2]
    / "lib" / "gemx" / "scripts" / "demo" / "demo_soma.py"
)


_SUBJECT_DIR_RE = re.compile(r"^[Ss]ubject(\d+)$")
_VIDEO_SUFFIXES = ("_syncdWithMocap.avi", "_syncdWithMocap.mp4",
                   "_sync.mp4", "_sync.avi")
_SKIP_SEQS = ("extrinsics", "static", "neutral")


def opencap_videos(opencap_root: Path,
                   subjects: list[int] | None,
                   cameras: list[str] | None,
                   exclude_activities: list[str] | None,
                   ) -> list[tuple[int, str, str, Path]]:
    """Enumerate `(subject_id, sequence, camera, video_path)` tuples.

    Walks the OpenCap LabValidation directory layout:

        subject{N}/Session*/Videos/Cam{0..4}/InputMedia/
            {sequence}/{sequence}_syncdWithMocap.avi

    The dataset's actual filename is `<sequence>_syncdWithMocap.avi`;
    we also accept `_sync.mp4` and `.mp4` variants for fixtures /
    transcoded copies. Subject-dir matching is case-insensitive (real
    distribution uses lowercase `subject{N}`; our older fixture path
    used `Subject{N}`). The `Session*/` middle path is optional —
    older test layouts skip it.

    Filters: `subjects`, `cameras`, and `exclude_activities` (matched
    against the sequence-id prefix, e.g. `drop_jump`). Calibration /
    static / neutral sequences are always skipped.
    """
    out: list[tuple[int, str, str, Path]] = []
    for sub_dir in sorted(opencap_root.iterdir() if opencap_root.is_dir() else []):
        m = _SUBJECT_DIR_RE.match(sub_dir.name)
        if not m or not sub_dir.is_dir():
            continue
        sub_id = int(m.group(1))
        if subjects is not None and sub_id not in subjects:
            continue
        # Real LabValidation has a Session*/ middle path; older fixtures don't.
        videos_parents = sorted(sub_dir.glob("Session*/Videos")) or [sub_dir / "Videos"]
        for videos_dir in videos_parents:
            if not videos_dir.is_dir():
                continue
            for cam_dir in sorted(videos_dir.glob("Cam*")):
                cam = cam_dir.name
                if cameras is not None and cam not in cameras:
                    continue
                input_media = cam_dir / "InputMedia"
                if not input_media.is_dir():
                    continue
                for seq_dir in sorted(input_media.iterdir()):
                    if not seq_dir.is_dir():
                        continue
                    seq = seq_dir.name
                    if seq in _SKIP_SEQS:
                        continue
                    if exclude_activities and any(
                        seq.startswith(act) for act in exclude_activities
                    ):
                        continue
                    video = next(
                        (seq_dir / f"{seq}{suf}" for suf in _VIDEO_SUFFIXES
                         if (seq_dir / f"{seq}{suf}").exists()),
                        None,
                    )
                    if video is not None:
                        out.append((sub_id, seq, cam, video))
    return out


def post_process_gemx(demo_output_dir: Path,
                      out_npz: Path) -> None:
    """Convert GEM-X demo_soma output to the bundle's `.npz` format.

    GEM-X demo_soma writes `<output_root>/<video_stem>/hpe_results.pt`
    containing `body_params_global = {body_pose, global_orient, transl,
    identity_coeffs, scale_params}`. We replay those through SomaLayer
    with an intercepted batched_skinning.pose call to grab the world
    transforms (T, J=78, 4, 4); the rotation matrices are the upper-
    left 3×3 of each. Joint names come from `SOMA_neutral.npz`'s
    `joint_names` (78 strings, canonical SOMA order).

    Rest-pose world transforms are emitted as identity (J, 3, 3). The
    `soma_gemx_v14` calibration was fit against world-frame rotation
    matrices directly (the calibration absorbs the skeleton's bind-
    pose orientation into its learned axes), so `extract` round-trips
    correctly when fed identity rest matrices. Custom calibrations
    that want true bind-pose-relative motion can override by reading
    `soma.soma._cached_bind_transforms_world` after the forward pass.
    """
    import torch
    project_root = Path(__file__).resolve().parents[2] / "lib" / "gemx"
    for extra in (project_root, project_root / "third_party" / "soma",
                  project_root / "third_party" / "sam-3d-body"):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    from gem.utils.soma_utils.soma_layer import SomaLayer

    hpe_path = next(demo_output_dir.glob("**/hpe_results.pt"), None)
    if hpe_path is None:
        raise FileNotFoundError(
            f"no hpe_results.pt under {demo_output_dir}; demo_soma may have failed.")
    pred = torch.load(hpe_path, weights_only=False, map_location="cpu")
    if "body_params_global" not in pred:
        raise KeyError(f"hpe_results.pt missing 'body_params_global'; "
                       f"got keys: {list(pred)}")
    params = pred["body_params_global"]
    T = params["body_pose"].shape[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    soma_assets = project_root / "third_party" / "soma" / "assets"
    soma = SomaLayer(data_root=str(soma_assets), device=device,
                     identity_model_type="mhr", low_lod=True).to(device)

    # Intercept batched_skinning.pose to capture world transforms.
    original_pose = soma.soma.batched_skinning.pose
    captured: list = []

    def intercept(*args, **kwargs):
        kwargs["return_transforms"] = True
        vertices, T_world = original_pose(*args, **kwargs)
        captured.append(T_world.detach().cpu())
        return vertices, T_world

    soma.soma.batched_skinning.pose = intercept
    with torch.no_grad():
        params_dev = {k: v.to(device) for k, v in params.items()}
        # SomaLayer.forward wants (B, 76, 3) body_pose; reshape (T, 228)
        body_pose = params_dev["body_pose"].reshape(T, 76, 3).unsqueeze(0)
        soma(
            global_orient=params_dev["global_orient"].unsqueeze(0),
            body_pose=body_pose,
            identity_coeffs=params_dev["identity_coeffs"].unsqueeze(0),
            scale_params=params_dev["scale_params"].unsqueeze(0),
            transl=params_dev["transl"].unsqueeze(0),
            pose2rot=True,
        )
    soma.soma.batched_skinning.pose = original_pose
    if not captured:
        raise RuntimeError("SomaLayer did not call batched_skinning.pose; "
                           "intercept missed.")
    T_world = captured[0].numpy()           # (T, J, 4, 4) or (1, T, J, 4, 4)
    if T_world.ndim == 5:
        T_world = T_world.reshape(-1, *T_world.shape[2:])
    global_rots = T_world[..., :3, :3].astype(np.float32)  # (T, J, 3, 3)

    J = global_rots.shape[1]
    rest_global_rots = np.broadcast_to(np.eye(3, dtype=np.float32),
                                       (J, 3, 3)).copy()

    soma_neutral = np.load(soma_assets / "SOMA_neutral.npz", allow_pickle=True)
    joint_names = np.array(soma_neutral["joint_names"], dtype=str)
    if len(joint_names) != J:
        raise ValueError(
            f"SOMA joint_names count {len(joint_names)} != global_rots J={J}")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz,
             frame_idx=np.arange(global_rots.shape[0], dtype=np.int32),
             joint_names=joint_names,
             global_rots=global_rots,
             rest_global_rots=rest_global_rots)
    print(f"    wrote {out_npz} ({global_rots.shape[0]} frames × "
          f"{global_rots.shape[1]} joints)")


def main() -> int:
    parser = argparse.ArgumentParser(prog="run_gemx")
    parser.add_argument("--opencap-root", type=Path, required=True,
                        help="root of the input video tree — see the "
                             "module docstring for the expected layout. "
                             "The OpenCap LabValidation cohort is the "
                             "canonical example, but any directory in "
                             "the same shape works.")
    parser.add_argument("--weights-dir", type=Path,
                        default=Path(__file__).resolve().parents[2]
                                / "lib" / "gemx" / "weights",
                        help="directory holding GEM-X model weights "
                             "(see tools/fetch_weights/).")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="destination for per-trial .npz files.")
    parser.add_argument("--subjects", default=None,
                        help="comma-separated subject ids (default: all).")
    parser.add_argument("--cameras", default=None,
                        help="comma-separated camera labels (default: all).")
    parser.add_argument("--exclude-activities", default=None,
                        help="comma-separated sequence-id prefixes to skip.")
    parser.add_argument("--gemx-tmp", type=Path, default=Path("/tmp/gemx_demo"),
                        help="scratch directory for demo_soma's per-video output.")
    args = parser.parse_args()

    if not GEMX_DEMO.exists():
        print(f"GEM-X demo not found at {GEMX_DEMO}", file=sys.stderr)
        return 2
    if not args.weights_dir.is_dir():
        print(f"weights dir {args.weights_dir} not found — run "
              f"tools/fetch_weights/fetch_weights.py first.", file=sys.stderr)
        return 2

    subjects = ([int(x) for x in args.subjects.split(",")]
                if args.subjects else None)
    cameras = (args.cameras.split(",") if args.cameras else None)
    exclude = (args.exclude_activities.split(",")
               if args.exclude_activities else None)

    trials = opencap_videos(args.opencap_root, subjects, cameras, exclude)
    print(f"[run_gemx] {len(trials)} trials to process")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.gemx_tmp.mkdir(parents=True, exist_ok=True)

    for i, (sub, seq, cam, video) in enumerate(trials):
        out_npz = args.output_dir / f"Subject{sub}" / f"{seq}_{cam}.npz"
        if out_npz.exists():
            print(f"  [{i+1}/{len(trials)}] skip (exists): {out_npz.name}")
            continue
        out_npz.parent.mkdir(parents=True, exist_ok=True)

        # Run demo_soma on the video. demo_soma writes intermediate
        # tensor files under --output_root; we then post-process them
        # into our bundle .npz format.
        demo_out = args.gemx_tmp / f"Subject{sub}_{seq}_{cam}"
        cmd = [
            sys.executable, str(GEMX_DEMO),
            "--video", str(video),
            "--output_root", str(demo_out),
            "--ckpt", str(args.weights_dir / "gem_soma.ckpt"),
            "--sam3d_ckpt_path", str(args.weights_dir / "sam3d_body.ckpt"),
        ]
        print(f"  [{i+1}/{len(trials)}] running GEM-X on {video.name} …")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            print(f"    GEM-X failed (exit {proc.returncode}); skipping")
            continue

        post_process_gemx(demo_out, out_npz)
        print(f"    wrote {out_npz}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
