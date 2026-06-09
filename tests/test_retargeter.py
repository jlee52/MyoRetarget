"""Tests for MyoLegRetargeter."""

import numpy as np
import mujoco
import pytest

from myoretarget.core.retargeter import MyoLegRetargeter


@pytest.fixture
def retargeter():
    """Create a retargeter with default config."""
    return MyoLegRetargeter(verbose=False)


def _standing_frame():
    """Create a synthetic standing-pose human_data frame."""
    # Approximate standing SMPL-X joint positions (Z-up)
    return {
        "pelvis": (np.array([0.0, 0.0, 0.95]), np.array([0.5, 0.5, 0.5, 0.5])),
        "right_hip": (np.array([0.0, -0.08, 0.85]), np.array([0.5, 0.5, 0.5, 0.5])),
        "left_hip": (np.array([0.0, 0.08, 0.85]), np.array([0.5, 0.5, 0.5, 0.5])),
        "right_knee": (np.array([0.0, -0.08, 0.48]), np.array([0.5, 0.5, 0.5, 0.5])),
        "left_knee": (np.array([0.0, 0.08, 0.48]), np.array([0.5, 0.5, 0.5, 0.5])),
        "right_ankle": (np.array([0.0, -0.08, 0.08]), np.array([0.5, 0.5, 0.5, 0.5])),
        "left_ankle": (np.array([0.0, 0.08, 0.08]), np.array([0.5, 0.5, 0.5, 0.5])),
        "right_foot": (np.array([0.1, -0.08, 0.02]), np.array([0.5, 0.5, 0.5, 0.5])),
        "left_foot": (np.array([0.1, 0.08, 0.02]), np.array([0.5, 0.5, 0.5, 0.5])),
        "spine3": (np.array([0.0, 0.0, 1.3]), np.array([0.5, 0.5, 0.5, 0.5])),
        "right_heel": (np.array([-0.05, -0.08, 0.02]), np.array([0.5, 0.5, 0.5, 0.5])),
        "left_heel": (np.array([-0.05, 0.08, 0.02]), np.array([0.5, 0.5, 0.5, 0.5])),
    }


class TestModelLoading:
    def test_model_loads(self, retargeter):
        assert retargeter.model is not None
        assert retargeter.model.nbody > 0
        assert retargeter.model.njnt > 0

    def test_expected_bodies(self, retargeter):
        body_names = set()
        for i in range(retargeter.model.nbody):
            name = mujoco.mj_id2name(
                retargeter.model, mujoco.mjtObj.mjOBJ_BODY, i
            )
            body_names.add(name)
        for expected in ["pelvis", "femur_r", "femur_l", "tibia_r", "tibia_l",
                         "talus_r", "talus_l", "calcn_r", "calcn_l",
                         "toes_r", "toes_l", "torso"]:
            assert expected in body_names, f"Missing body: {expected}"

    def test_dof_count(self, retargeter):
        # MyoLeg: 6 (freejoint) + 14*2 (legs) = 34 DOFs
        assert retargeter.model.nv == 34


class TestRetargeting:
    def test_retarget_returns_qpos(self, retargeter):
        frame = _standing_frame()
        qpos = retargeter.retarget(frame)
        assert qpos.shape == (retargeter.model.nq,)

    def test_retarget_qpos_finite(self, retargeter):
        frame = _standing_frame()
        qpos = retargeter.retarget(frame)
        assert np.all(np.isfinite(qpos))

    def test_pelvis_height_reasonable(self, retargeter):
        frame = _standing_frame()
        qpos = retargeter.retarget(frame)
        pelvis_z = qpos[2]  # root Z
        assert 0.5 < pelvis_z < 1.5, f"Pelvis height {pelvis_z} out of range"

    def test_ground_contact_no_penetration(self, retargeter):
        retargeter.fix_ground_contact = True
        frame = _standing_frame()
        qpos = retargeter.retarget(frame)

        data = mujoco.MjData(retargeter.model)
        data.qpos[:] = qpos
        mujoco.mj_forward(retargeter.model, data)

        for name in ["calcn_r", "calcn_l", "toes_r", "toes_l"]:
            bid = mujoco.mj_name2id(
                retargeter.model, mujoco.mjtObj.mjOBJ_BODY, name
            )
            z = data.xpos[bid][2]
            assert z >= 0, f"{name} Z={z:.4f} is below ground"

    def test_multiple_frames_sequential(self, retargeter):
        frame = _standing_frame()
        for _ in range(5):
            qpos = retargeter.retarget(frame)
        assert np.all(np.isfinite(qpos))

    def test_batch_retarget(self, retargeter):
        frames = [_standing_frame() for _ in range(3)]
        result = retargeter.retarget_motion(frames)
        assert result["root_pos"].shape == (3, 3)
        assert result["root_rot"].shape == (3, 4)
        assert result["dof_pos"].shape[0] == 3


class TestBoneChainScaling:
    def test_chain_scaling_changes_targets(self, retargeter):
        # Without chain scaling
        retargeter._use_chain_scaling = False
        frame1 = _standing_frame()
        retargeter._update_targets(frame1)
        targets_no_chain = {k: v[0].copy() for k, v in retargeter.scaled_human_data.items()}

        # Reset and enable chain scaling (mock bone scales)
        retargeter._use_chain_scaling = True
        retargeter._bone_scales = {
            "right_hip": 1.1, "right_knee": 0.95, "right_ankle": 0.97, "right_foot": 0.97,
            "left_hip": 1.1, "left_knee": 0.95, "left_ankle": 0.97, "left_foot": 0.97,
        }
        retargeter._bone_chains = [
            ["pelvis", "right_hip", "right_knee", "right_ankle", "right_foot"],
            ["pelvis", "left_hip", "left_knee", "left_ankle", "left_foot"],
        ]
        retargeter._calcn_offset_r = np.array([-0.01, 0.05, -0.04])
        retargeter._calcn_offset_l = np.array([-0.01, -0.05, -0.04])
        retargeter._toes_offset_r = np.array([0.13, 0.01, -0.04])
        retargeter._toes_offset_l = np.array([0.13, -0.01, -0.04])

        frame2 = _standing_frame()
        retargeter._update_targets(frame2)
        targets_chain = {k: v[0].copy() for k, v in retargeter.scaled_human_data.items()}

        # At least some positions should differ
        diffs = sum(
            1 for k in targets_no_chain
            if k in targets_chain and not np.allclose(targets_no_chain[k], targets_chain[k])
        )
        assert diffs > 0, "Chain scaling should change target positions"


class TestJointLimitClamping:
    def test_clamp_keeps_within_limits(self, retargeter):
        # Force a joint out of range
        for i in range(retargeter.model.njnt):
            if retargeter.model.jnt_limited[i]:
                qadr = retargeter.model.jnt_qposadr[i]
                hi = retargeter.model.jnt_range[i][1]
                retargeter.configuration.data.qpos[qadr] = hi + 1.0
        retargeter._clamp_to_joint_limits()

        for i in range(retargeter.model.njnt):
            if retargeter.model.jnt_limited[i]:
                qadr = retargeter.model.jnt_qposadr[i]
                lo, hi = retargeter.model.jnt_range[i]
                val = retargeter.configuration.data.qpos[qadr]
                assert lo - 1e-6 <= val <= hi + 1e-6, (
                    f"Joint {i} qpos {val} outside [{lo}, {hi}]"
                )
