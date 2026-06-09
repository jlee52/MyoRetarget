"""SMPL-X motion data loading utilities.

Wraps smplx library to load AMASS NPZ files and extract per-frame
joint positions and orientations for retargeting.
"""

import os

import numpy as np
import smplx
import torch
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation as R, Slerp


def load_smplx_file(smplx_file: str, body_model_path: str):
    """Load an AMASS NPZ file and create the SMPL-X body model.

    Args:
        smplx_file: Path to AMASS .npz file.
        body_model_path: Path to directory containing smplx/ body models.

    Returns:
        Tuple of (smplx_data, body_model, smplx_output, human_height).
    """
    smplx_data = np.load(smplx_file, allow_pickle=True)

    # Auto-detect body model file extension
    smplx_model_dir = os.path.join(body_model_path, "smplx")
    gender = str(smplx_data["gender"])
    if os.path.exists(os.path.join(smplx_model_dir, f"SMPLX_{gender.upper()}.npz")):
        ext = "npz"
    else:
        ext = "pkl"

    # num_betas must match the data (AMASS uses 16, the smplx default is 10),
    # otherwise the shape coefficients won't line up with the model's shapedirs.
    num_frames = smplx_data["pose_body"].shape[0]
    if "num_betas" in smplx_data.files:
        num_betas = int(smplx_data["num_betas"])
    else:
        num_betas = smplx_data["betas"].shape[-1]

    body_model = smplx.create(
        body_model_path, "smplx", gender=gender, use_pca=False, ext=ext,
        num_betas=num_betas,
    )

    # The model keeps its default batch_size=1, so betas auto-expands to
    # num_frames inside the forward pass, but the default expression tensor
    # does not. Pass an explicit per-frame expression to keep batch sizes
    # aligned for the internal torch.cat([betas, expression]).
    smplx_output = body_model(
        betas=torch.tensor(smplx_data["betas"]).float().view(1, -1),
        global_orient=torch.tensor(smplx_data["root_orient"]).float(),
        body_pose=torch.tensor(smplx_data["pose_body"]).float(),
        transl=torch.tensor(smplx_data["trans"]).float(),
        expression=torch.zeros(num_frames, body_model.num_expression_coeffs).float(),
        left_hand_pose=torch.zeros(num_frames, 45).float(),
        right_hand_pose=torch.zeros(num_frames, 45).float(),
        jaw_pose=torch.zeros(num_frames, 3).float(),
        leye_pose=torch.zeros(num_frames, 3).float(),
        reye_pose=torch.zeros(num_frames, 3).float(),
        return_full_pose=True,
    )

    if len(smplx_data["betas"].shape) == 1:
        human_height = 1.66 + 0.1 * smplx_data["betas"][0]
    else:
        human_height = 1.66 + 0.1 * smplx_data["betas"][0, 0]

    return smplx_data, body_model, smplx_output, human_height


def get_smplx_frames(smplx_data, body_model, smplx_output, tgt_fps: int = 30):
    """Extract per-frame joint positions and orientations with FPS alignment.

    Uses SLERP for rotation interpolation and linear for position.

    Args:
        smplx_data: Data from np.load.
        body_model: SMPL-X body model.
        smplx_output: Output from body_model forward pass.
        tgt_fps: Target frames per second.

    Returns:
        Tuple of (frames_list, aligned_fps).
        Each frame is a dict: {joint_name: (position_xyz, quaternion_wxyz)}.
    """
    from smplx.joint_names import JOINT_NAMES

    src_fps = float(smplx_data["mocap_frame_rate"])
    joints = smplx_output.joints.detach().numpy()  # (N, n_joints, 3)
    full_pose = smplx_output.full_pose.detach().numpy()  # (N, n_joints*3)
    num_frames = joints.shape[0]
    num_body_joints = 22

    # Source timestamps
    src_times = np.arange(num_frames) / src_fps
    duration = src_times[-1]

    # Target timestamps
    num_tgt_frames = int(duration * tgt_fps) + 1
    tgt_times = np.arange(num_tgt_frames) / tgt_fps
    tgt_times = tgt_times[tgt_times <= duration]
    aligned_fps = tgt_fps if len(tgt_times) > 1 else src_fps

    # Compute global orientations from axis-angle
    global_orient = smplx_data["root_orient"]  # (N, 3)
    body_pose = smplx_data["pose_body"]  # (N, 63)

    # Build per-joint rotation matrices
    all_rotations = np.zeros((num_frames, num_body_joints, 3, 3))
    for f in range(num_frames):
        all_rotations[f, 0] = R.from_rotvec(global_orient[f]).as_matrix()
        for j in range(1, num_body_joints):
            idx = (j - 1) * 3
            all_rotations[f, j] = R.from_rotvec(body_pose[f, idx:idx + 3]).as_matrix()

    # Compute global orientations via forward kinematics
    parents = body_model.parents.numpy()
    global_rotations = np.zeros_like(all_rotations)
    for f in range(num_frames):
        for j in range(num_body_joints):
            if j == 0:
                global_rotations[f, j] = all_rotations[f, j]
            else:
                parent = parents[j]
                if parent < num_body_joints:
                    global_rotations[f, j] = global_rotations[f, parent] @ all_rotations[f, j]
                else:
                    global_rotations[f, j] = all_rotations[f, j]

    # Convert global rotations to quaternions with sign continuity.
    # Quaternion q and -q represent the same rotation, but sign flips
    # cause discontinuities that break SLERP interpolation and IK.
    global_quats = np.zeros((num_frames, num_body_joints, 4))  # wxyz
    for j in range(num_body_joints):
        for f in range(num_frames):
            q = R.from_matrix(global_rotations[f, j]).as_quat(scalar_first=True)
            if f > 0 and np.dot(q, global_quats[f - 1, j]) < 0:
                q = -q  # flip to same hemisphere as previous frame
            global_quats[f, j] = q

    # Interpolate positions (linear) and rotations (SLERP)
    frames = []
    for ti, t in enumerate(tgt_times):
        # Find surrounding source frames
        idx = t * src_fps
        i0 = int(np.floor(idx))
        i1 = min(i0 + 1, num_frames - 1)
        alpha = idx - i0

        frame = {}
        for j in range(num_body_joints):
            name = JOINT_NAMES[j]
            # Interpolate position
            pos = (1 - alpha) * joints[i0, j] + alpha * joints[i1, j]
            # Interpolate global rotation via SLERP (using sign-continuous quats)
            r0 = R.from_quat(global_quats[i0, j], scalar_first=True)
            r1 = R.from_quat(global_quats[i1, j], scalar_first=True)
            if alpha < 1e-6:
                rot = r0
            elif alpha > 1 - 1e-6:
                rot = r1
            else:
                key_rots = R.concatenate([r0, r1])
                slerp = Slerp([0, 1], key_rots)
                rot = slerp(alpha)
            quat = rot.as_quat(scalar_first=True)

            # Interpolate local rotation via SLERP
            lr0 = R.from_matrix(all_rotations[i0, j])
            lr1 = R.from_matrix(all_rotations[i1, j])
            if alpha < 1e-6:
                local_rot = lr0
            elif alpha > 1 - 1e-6:
                local_rot = lr1
            else:
                local_rot = Slerp([0, 1], R.concatenate([lr0, lr1]))(alpha)

            frame[name] = (pos.copy(), quat, local_rot.as_rotvec())

        frames.append(frame)

    return frames, aligned_fps
