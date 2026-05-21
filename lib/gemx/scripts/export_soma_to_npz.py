import torch
import numpy as np
import sys
import os
from pathlib import Path

# IMPORTANT: Ensure the gem-x and third_party/sam-3d-body paths are accessible
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
    
soma_root = project_root / "third_party" / "soma"
if str(soma_root) not in sys.path:
    sys.path.insert(0, str(soma_root))

sam3db_root = project_root / "third_party" / "sam-3d-body"
if str(sam3db_root) not in sys.path:
    sys.path.insert(0, str(sam3db_root))

from gem.utils.soma_utils.soma_layer import SomaLayer

def _get_body_params(pred, key):
    if key in pred:
        return pred[key]
    if key.startswith("body_params_"):
        suffix = key.replace("body_params_", "")
        target_tail = f"_params_{suffix}"
        for k in pred:
            if k.endswith(target_tail):
                return pred[k]
    raise KeyError(f"Missing `{key}` output.")

def export_soma_to_npz(hpe_results_path, soma_assets_dir="inputs/soma_assets", out_file="soma_armature.npz", use_global_params=True):
    # Load predictions
    print(f"Loading PyTorch data from {hpe_results_path}...")
    pred = torch.load(hpe_results_path, map_location="cpu")
    
    # Extract params (either global or incam)
    param_key = "body_params_global" if use_global_params else "body_params_incam"
    body_params = _get_body_params(pred, param_key)
    
    # Initialize SOMA
    print("Initializing SomaLayer...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # Ensure body params are on the correct device
    for k, v in body_params.items():
        if isinstance(v, torch.Tensor):
            body_params[k] = v.to(device)

    soma = SomaLayer(
        data_root=soma_assets_dir,
        low_lod=True,
        device=device,
        identity_model_type="mhr",
        mode="warp",
    )
    
    # We intercept local rotations and root translations instead
    # soma_out['vertices'] is what it computes
    # Original batched_skinning.pose:
    # def pose(self, local_rotations, hips_translations, ...): return ...
    
    # Let's intercept to get the T_world sequence as a fallback if needed
    original_pose = soma.soma.batched_skinning.pose
    t_world_list = []
    
    def intercept_pose(*args, **kwargs):
        kwargs["return_transforms"] = True
        vertices, T_world = original_pose(*args, **kwargs)
        t_world_list.append(T_world)
        return vertices, T_world
        
    soma.soma.batched_skinning.pose = intercept_pose
    
    # Generate vertices and poses for all frames
    print("Generating skeletal data over time...")
    with torch.no_grad():
        soma_out = soma(**body_params)
        
        # We don't save the animated vertices, just the rest shape
        # soma.soma._cached_rest_shape output is shape [B, V, 3]. We take batch 0.
        rest_shape = soma.soma._cached_rest_shape[0].cpu().numpy()
        faces = soma.faces.long().cpu().numpy()
        
        # Bind transforms define the rest pose of the joints
        bind_transforms = soma.soma._cached_bind_transforms_world[0].cpu().numpy()
        
        # Parents array for building the hierarchy
        parents = soma.soma.joint_parent_ids.cpu().numpy()
        
        # Skinning weights for applying the armature to the mesh
        skinning_weights = soma.soma.skinning_weights.cpu().numpy()
             
    T_world_sequence = t_world_list[0].cpu().numpy() # [Frames, Joints, 4, 4]
    
    # SOMA pose outputs often ZERO out the translation for T_world and apply it only to final vertices.
    # We must explicitly extract the global translation vector.
    transl = body_params.get("transl", torch.zeros((T_world_sequence.shape[0], 3)))
    if transl.ndim == 3: transl = transl[0]
    root_translation = transl.cpu().numpy()
    
    print(f"Generated {T_world_sequence.shape[0]} frames of skeletal animation.")
    
    # Save to NPZ
    np.savez(
        out_file, 
        rest_shape=rest_shape, 
        faces=faces, 
        bind_transforms=bind_transforms,
        parents=parents,
        skinning_weights=skinning_weights,
        T_world_sequence=T_world_sequence,
        root_translation=root_translation
    )
    print(f"Successfully saved armature data to {out_file}")

if __name__ == "__main__":
    # Accept paths via env vars (set by export_soma_glb.py orchestrator)
    # or fall back to hardcoded paths for manual use
    hpe_results_path = os.environ.get(
        "HPE_RESULTS_PATH",
        r"D:\AI\GEM\GEM-X\outputs\demo_soma\30fps_endure_lado_0313-0470\hpe_results.pt",
    )
    soma_assets_dir = os.environ.get(
        "SOMA_ASSETS_DIR",
        r"d:\AI\GEM\GEM-X\inputs\soma_assets",
    )
    out_file = os.environ.get(
        "OUTPUT_FILE",
        r"D:\AI\GEM\GEM-X\outputs\demo_soma\30fps_endure_lado_0313-0470\soma_armature.npz",
    )

    if os.path.exists(hpe_results_path):
        export_soma_to_npz(hpe_results_path, soma_assets_dir, out_file, use_global_params=True)
    else:
        print(f"File not found: {hpe_results_path}")
