import bpy
import numpy as np
import os
import mathutils

def load_armature_to_blender(npz_file_path):
    print(f"Loading Armature data from {npz_file_path}...")
    data = np.load(npz_file_path)
    
    rest_shape = data["rest_shape"]              # Shape: (V, 3)
    faces = data["faces"]                        # Shape: (F, 3)
    bind_transforms = data["bind_transforms"]    # Shape: (J, 4, 4)
    parents = data["parents"]                    # Shape: (J,)
    skinning_weights = data["skinning_weights"]  # Shape: (V, J)
    T_world_sequence = data["T_world_sequence"]  # Shape: (Frames, J, 4, 4)
    if "root_translation" in data:
        root_translation = data["root_translation"]
    else:
        root_translation = np.zeros((T_world_sequence.shape[0], 3))
    
    num_frames, num_joints, _, _ = T_world_sequence.shape
    num_verts = rest_shape.shape[0]
    
    print(f"Loaded {num_frames} frames, {num_joints} joints, {num_verts} vertices.")
    
    # ==========================
    # 1. Create Rest Pose Mesh
    # ==========================
    mesh_name = "SAM3D_Mesh"
    obj_name = "SAM3D_Body"
    
    # Remove existing
    if obj_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[obj_name], do_unlink=True)
    if mesh_name in bpy.data.meshes:
        bpy.data.meshes.remove(bpy.data.meshes[mesh_name], do_unlink=True)
        
    mesh = bpy.data.meshes.new(mesh_name)
    mesh.from_pydata(rest_shape.tolist(), [], faces.tolist())
    mesh.update()
    
    mesh_obj = bpy.data.objects.new(obj_name, mesh)
    bpy.context.collection.objects.link(mesh_obj)
    
    # ==========================
    # 2. Create Armature
    # ==========================
    arm_name = "SAM3D_Armature"
    arm_obj_name = "SAM3D_Rig"
    
    if arm_obj_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[arm_obj_name], do_unlink=True)
    if arm_name in bpy.data.armatures:
        bpy.data.armatures.remove(bpy.data.armatures[arm_name], do_unlink=True)
        
    armature = bpy.data.armatures.new(arm_name)
    arm_obj = bpy.data.objects.new(arm_obj_name, armature)
    bpy.context.collection.objects.link(arm_obj)
    
    # Parent Mesh to Armature (without moving it)
    mesh_obj.parent = arm_obj
    
    # Make armature active and enter edit mode
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')
    
    edit_bones = []
    # Create bones and assign their rest pose matrices
    for j in range(num_joints):
        bone = armature.edit_bones.new(f"Bone_{j}")
        edit_bones.append(bone)
        
        # Set rest pose accurately before pointing tails
        matrix = mathutils.Matrix(bind_transforms[j].tolist())
        bone.matrix = matrix
        
        # Point the tail towards the first child to connect bones visually
        children = [i for i, p in enumerate(parents) if p == j]
        if children:
            child_head = mathutils.Vector(bind_transforms[children[0]][:3, 3])
            if (child_head - bone.head).length > 0.001:
                bone.tail = child_head
            else:
                bone.length = 0.05
        else:
            # Leaf bones
            bone.length = 0.05
            
    # Assign parents and connect them structurally
    for j in range(num_joints):
        p = parents[j]
        if p >= 0 and p != j:
            edit_bones[j].parent = edit_bones[p]
            # Connect if the heads match the parent's tail
            if (edit_bones[j].head - edit_bones[p].tail).length < 0.001:
                edit_bones[j].use_connect = True
                
    bpy.ops.object.mode_set(mode='OBJECT')
    
    # ==========================
    # 3. Add Armature Modifier and Vertex Groups
    # ==========================
    mod = mesh_obj.modifiers.new(name="Armature", type='ARMATURE')
    mod.object = arm_obj
    
    # Create vertex groups
    vgs = []
    for j in range(num_joints):
        vgs.append(mesh_obj.vertex_groups.new(name=f"Bone_{j}"))
        
    # Assign skinning weights (dense matrix [V, J])
    for v in range(num_verts):
        weights = skinning_weights[v]
        # Only add non-zero weights
        for j in range(num_joints):
            w = float(weights[j])
            if w > 1e-4:
                vgs[j].add([v], w, 'REPLACE')
                
    # ==========================
    # 4. Animate Armature in Pose Mode
    # ==========================
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='POSE')
    
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = num_frames
    bpy.context.scene.render.fps = 30
    
    print("Creating Keyframes for armature animation...")
    
    # Ensure bones use Quaternions to avoid Gimbal lock interpolations
    for j in range(num_joints):
        arm_obj.pose.bones[f"Bone_{j}"].rotation_mode = 'QUATERNION'
    
    # Update scene
    bpy.context.view_layer.update()
    
    for f in range(num_frames):
        for j in range(num_joints):
            pose_bone = arm_obj.pose.bones[f"Bone_{j}"]
            
            # Source matrices from PyTorch
            T_world = mathutils.Matrix(T_world_sequence[f, j].tolist())
            T_bind = mathutils.Matrix(bind_transforms[j].tolist())
            
            # The exact world matrix this bone should have in Blender to achieve 
            # the identical vertex deformation as PyTorch, adapting to any EditBone visual adjustments.
            M_world = T_world @ T_bind.inverted() @ pose_bone.bone.matrix_local
            
            p = parents[j]
            if p >= 0 and p != j:
                parent_bone = arm_obj.pose.bones[f"Bone_{p}"]
                
                T_world_p = mathutils.Matrix(T_world_sequence[f, p].tolist())
                T_bind_p = mathutils.Matrix(bind_transforms[p].tolist())
                parent_M_world = T_world_p @ T_bind_p.inverted() @ parent_bone.bone.matrix_local
                
                # Rest local transform of the child relative to its parent
                Rest_local = parent_bone.bone.matrix_local.inverted() @ pose_bone.bone.matrix_local
                
                # The local matrix basis that results in M_world when multiplied by parent_M_world and Rest_local
                matrix_basis = (parent_M_world @ Rest_local).inverted() @ M_world
                
                # For non-root bones, only apply rotation to enforce a rigid connected hierarchy
                pose_bone.rotation_quaternion = matrix_basis.to_quaternion()
                
                if p == 0:
                    # Apply the mathematically mapped local translation to all children tearing from Bone_0
                    pose_bone.location = matrix_basis.translation
                    pose_bone.keyframe_insert(data_path="location", frame=f+1)
                else:
                    pose_bone.location = (0, 0, 0)
                    
                pose_bone.scale = (1, 1, 1)
                
                # Insert keyframes (only rotation needed, except for p=0 which got location above)
                pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=f+1)
            else:
                matrix_basis = pose_bone.bone.matrix_local.inverted() @ M_world
                
                # Bone_0 strictly stays at the origin and acts as a pure orientation pivot
                pose_bone.location = (0, 0, 0)
                pose_bone.rotation_quaternion = matrix_basis.to_quaternion()
                pose_bone.scale = matrix_basis.to_scale()
                
                # Insert keyframes for root
                pose_bone.keyframe_insert(data_path="location", frame=f+1)
                pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=f+1)
            
    # Fix interpolation to Linear
    if arm_obj.animation_data and arm_obj.animation_data.action:
        for fcurve in arm_obj.animation_data.action.fcurves:
            for kf in fcurve.keyframe_points:
                kf.interpolation = 'LINEAR'
                
    bpy.ops.object.mode_set(mode='OBJECT')
    
    import math
    arm_obj.rotation_euler = (math.radians(90), 0, 0)
    
    print("Armature Animation loaded successfully!")


if __name__ == "__main__":
    npz_file_path = r"d:\AI\GEM\GEM-X\outputs\demo_soma\30fps_concussion_frente_0223-0360\soma_armature.npz"
    if os.path.exists(npz_file_path):
        load_armature_to_blender(npz_file_path)
    else:
        print(f"NPZ file not found! Please run the export_soma_to_npz.py script first to generate {npz_file_path}.")
