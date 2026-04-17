#!/usr/bin/env python3
"""Convert MyoRetarget output (.pkl) to loco-mujoco Trajectory format (.npz).

Usage:
    python scripts/convert_to_locomujoco.py \
        --pkl_path output.pkl \
        --xml_path assets/myoleg/myoleg_mocap.xml \
        --output_path trajectory.npz
"""

import argparse
import os
import pickle
import sys

import mujoco
import numpy as np


def convert_pkl_to_trajectory(pkl_path: str, xml_path: str, output_path: str):
    """Convert MyoRetarget pkl to loco-mujoco Trajectory npz.

    Args:
        pkl_path: Path to MyoRetarget output pkl file.
        xml_path: Path to MuJoCo XML model file.
        output_path: Path to save the loco-mujoco trajectory npz.
    """
    # Load pkl
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    fps = data["fps"]
    root_pos = data["root_pos"]      # (N, 3)
    root_rot_xyzw = data["root_rot"] # (N, 4) xyzw convention
    dof_pos = data["dof_pos"]        # (N, ndof)
    N = len(root_pos)

    # Convert quaternion: xyzw -> wxyz (MuJoCo convention)
    root_rot_wxyz = root_rot_xyzw[:, [3, 0, 1, 2]]

    # Load MuJoCo model
    # Use absolute path so MuJoCo resolves relative includes from the XML's directory
    xml_path = os.path.abspath(xml_path)
    model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(model)

    # Reconstruct full qpos: [root_pos(3), root_rot_wxyz(4), dof_pos(ndof)]
    nq = model.nq
    nv = model.nv
    expected_nq = 3 + 4 + dof_pos.shape[1]
    assert nq == expected_nq, (
        f"Model nq={nq} != 3 + 4 + {dof_pos.shape[1]} = {expected_nq}. "
        f"Check that the XML model matches the retargeted motion data."
    )

    qpos_all = np.zeros((N, nq))
    qpos_all[:, :3] = root_pos
    qpos_all[:, 3:7] = root_rot_wxyz
    qpos_all[:, 7:] = dof_pos

    # Compute qvel via mj_differentiatePos (handles quaternion angular velocity)
    dt = 1.0 / fps
    qvel_all = np.zeros((N, nv))
    for i in range(1, N):
        mujoco.mj_differentiatePos(model, qvel_all[i], dt, qpos_all[i - 1], qpos_all[i])
    # First frame: copy from second frame
    if N > 1:
        qvel_all[0] = qvel_all[1]

    # Run forward kinematics to get xpos, xquat for all bodies
    nbody = model.nbody
    xpos_all = np.zeros((N, nbody, 3))
    xquat_all = np.zeros((N, nbody, 4))

    for i in range(N):
        mj_data.qpos[:] = qpos_all[i]
        mj_data.qvel[:] = qvel_all[i]
        mujoco.mj_forward(model, mj_data)
        xpos_all[i] = mj_data.xpos.copy()
        xquat_all[i] = mj_data.xquat.copy()

    # Collect joint info
    joint_names = []
    jnt_type = []
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        joint_names.append(name)
        jnt_type.append(int(model.jnt_type[i]))

    # Collect body info
    body_names = []
    for i in range(nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        body_names.append(name)

    # Build the npz dict matching loco-mujoco's Trajectory.load() expectations
    # TrajectoryInfo fields
    # Note: site_names is set to None so filter_and_extend skips site processing.
    # The environment adds mimic sites dynamically via _apply_spec_changes.
    nsite = 0
    traj_dict = {
        "joint_names": np.array(joint_names, dtype=object),
        "frequency": np.array(fps),
        "body_names": np.array(body_names, dtype=object),
        "site_names": np.array(None),
        "metadata": np.array(None),
    }

    # TrajectoryModel fields
    traj_dict.update({
        "njnt": np.array(model.njnt),
        "jnt_type": np.array(jnt_type),
        "nbody": np.array(nbody),
        "body_rootid": np.array(model.body_rootid),
        "body_weldid": np.array(model.body_weldid),
        "body_mocapid": np.array(model.body_mocapid),
        "body_pos": np.array(model.body_pos),
        "body_quat": np.array(model.body_quat),
        "body_ipos": np.array(model.body_ipos),
        "body_iquat": np.array(model.body_iquat),
        "nsite": np.array(nsite),
        "site_bodyid": np.array(model.site_bodyid) if nsite > 0 else np.array([]),
        "site_pos": np.array(model.site_pos) if nsite > 0 else np.array([]),
        "site_quat": np.array(model.site_quat) if nsite > 0 else np.array([]),
    })

    # TrajectoryData fields
    # xpos/xquat/cvel/subtree_com must be (N, nbody, dim) for reorder_bodies to work
    traj_dict.update({
        "qpos": qpos_all,
        "qvel": qvel_all,
        "xpos": xpos_all,                                      # (N, nbody, 3)
        "xquat": xquat_all,                                    # (N, nbody, 4)
        "cvel": np.zeros((N, nbody, 6)),                       # (N, nbody, 6)
        "subtree_com": np.zeros((N, nbody, 3)),                # (N, nbody, 3)
        "site_xpos": np.array([]),
        "site_xmat": np.array([]),
        "split_points": np.array([0, N]),
    })

    # Save
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez(output_path, **traj_dict)
    print(f"Saved loco-mujoco trajectory: {output_path}")
    print(f"  Frames: {N}, FPS: {fps}, nq: {nq}, nv: {nv}, nbody: {nbody}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert MyoRetarget pkl to loco-mujoco Trajectory npz"
    )
    parser.add_argument("--pkl_path", required=True, help="Path to MyoRetarget output .pkl")
    parser.add_argument("--xml_path", required=True, help="Path to MuJoCo XML model")
    parser.add_argument("--output_path", required=True, help="Output .npz path")
    args = parser.parse_args()

    convert_pkl_to_trajectory(args.pkl_path, args.xml_path, args.output_path)


if __name__ == "__main__":
    main()
