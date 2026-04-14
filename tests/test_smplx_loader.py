"""Tests for SMPL-X loading utilities."""

import os
import pytest
import numpy as np


# These tests require SMPL-X body models and AMASS data.
# Skip if not available.
BODY_MODEL_PATH = os.environ.get(
    "SMPLX_BODY_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "..", "assets", "body_models"),
)
SAMPLE_MOTION = os.environ.get(
    "SAMPLE_MOTION_PATH",
    None,
)

has_body_models = os.path.isdir(os.path.join(BODY_MODEL_PATH, "smplx"))
has_sample_motion = SAMPLE_MOTION is not None and os.path.isfile(SAMPLE_MOTION)


@pytest.mark.skipif(not has_body_models, reason="SMPL-X body models not found")
@pytest.mark.skipif(not has_sample_motion, reason="No sample motion file set")
class TestSmplxLoader:
    def test_load_smplx_file(self):
        from myoretarget.core.smplx_loader import load_smplx_file
        smplx_data, body_model, output, height = load_smplx_file(
            SAMPLE_MOTION, BODY_MODEL_PATH
        )
        assert height > 1.0
        assert height < 2.5
        assert output.joints.shape[1] > 20

    def test_get_frames(self):
        from myoretarget.core.smplx_loader import load_smplx_file, get_smplx_frames
        smplx_data, body_model, output, height = load_smplx_file(
            SAMPLE_MOTION, BODY_MODEL_PATH
        )
        frames, fps = get_smplx_frames(smplx_data, body_model, output, tgt_fps=30)
        assert len(frames) > 0
        assert fps > 0

        # Check frame structure
        frame = frames[0]
        assert "pelvis" in frame
        assert "left_hip" in frame
        pos, quat = frame["pelvis"]
        assert pos.shape == (3,)
        assert quat.shape == (4,)
