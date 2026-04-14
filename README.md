# MyoRetarget

SMPL-X to MyoLeg musculoskeletal motion retargeting.

Retargets human motion capture data (AMASS dataset, SMPL-X format) to the MyoLeg biomechanical model (MyoSuite) using position-dominant inverse kinematics with per-subject bone-chain scaling.

## Features

- Position-dominant IK for biomechanical models with oblique joint axes
- Adaptive per-subject bone-chain scaling from SMPL-X body shape
- Per-frame ground contact correction (prevents penetration)
- Dual foot targets (toes + synthesized heel)
- MuJoCo viewer with reference marker overlay and video recording
- MPJPE: 17.5mm on AMASS walking motions

## Prerequisites

1. **MyoSuite simhive** (MyoLeg model files):
```bash
cd /path/to/myosuite
git submodule update --init myosuite/simhive/myo_sim
```

2. **SMPL-X body models** (download from https://smpl-x.is.tue.mpg.de/):
Place in `assets/body_models/smplx/` (SMPLX_NEUTRAL.pkl, etc.)

3. **AMASS motion data** (download from https://amass.is.tue.mpg.de/):
Any `.npz` file in SMPL-X format.

## Installation

```bash
pip install -e .

# For development:
pip install -e ".[dev]"
```

## Quick Start

```bash
# Visualize retargeting
python scripts/retarget.py \
  --motion_file /path/to/motion.npz \
  --body_model_path /path/to/body_models

# Save retargeted motion
python scripts/retarget.py \
  --motion_file /path/to/motion.npz \
  --body_model_path /path/to/body_models \
  --save_path output.pkl

# Record video (1920x1080)
python scripts/retarget.py \
  --motion_file /path/to/motion.npz \
  --body_model_path /path/to/body_models \
  --record_video
```

## Python API

```python
from myoretarget import MyoLegRetargeter
from myoretarget.core.smplx_loader import load_smplx_file, get_smplx_frames

# Load motion data
smplx_data, body_model, smplx_output, height = load_smplx_file(
    "motion.npz", "path/to/body_models"
)
frames, fps = get_smplx_frames(smplx_data, body_model, smplx_output)

# Initialize retargeter
retargeter = MyoLegRetargeter(actual_human_height=height)
retargeter.adapt_scale_to_human(body_model, smplx_data)

# Retarget single frame
qpos = retargeter.retarget(frames[0])

# Retarget full motion
result = retargeter.retarget_motion(frames)
# result["root_pos"]: (N, 3)
# result["root_rot"]: (N, 4) xyzw
# result["dof_pos"]:  (N, 28)
```

## Output Format

```python
{
    "fps": 30,
    "root_pos": ndarray (N, 3),   # pelvis XYZ
    "root_rot": ndarray (N, 4),   # quaternion xyzw
    "dof_pos":  ndarray (N, 28),  # joint angles
}
```

DOF order per leg (R then L): hip_flexion, hip_adduction, hip_rotation,
knee_translation2, knee_translation1, knee_angle, knee_rotation2,
knee_rotation3, ankle_angle, subtalar_angle, mtp_angle,
patella_beta_translation2, patella_beta_translation1, patella_beta_rotation1.

## MyoLeg XML Path

The default XML (`myoretarget/assets/myoleg_mocap.xml`) expects MyoSuite's simhive
at `../../../../myosuite/` relative to the XML. Override with `--xml_path` if your
directory layout differs.

## Tests

```bash
pytest tests/ -v
```

For SMPL-X loader tests, set environment variables:
```bash
export SMPLX_BODY_MODEL_PATH=/path/to/body_models
export SAMPLE_MOTION_PATH=/path/to/motion.npz
pytest tests/ -v
```

## Architecture

```
myoretarget/
    core/
        retargeter.py      # MyoLegRetargeter: IK solver with MyoLeg adaptations
        smplx_loader.py    # SMPL-X data loading and FPS alignment
        viewer.py          # MuJoCo viewer with reference overlay
    config/
        smplx_to_myoleg.json  # IK weights and joint mappings
    assets/
        myoleg_mocap.xml      # Standalone MyoLeg MuJoCo scene
```

See [DOC_MYOLEG.md](DOC_MYOLEG.md) for detailed technical documentation.

## Dependencies

| Package | Purpose | Required by |
|---|---|---|
| mujoco | Physics engine, FK, visualization | Core |
| mink | Differential IK solver | Core |
| smplx | SMPL-X body model | Data loading |
| torch | Tensor operations for SMPL-X | Data loading |
| scipy | Rotation math (Slerp, euler) | Core |
| imageio | Video recording | Viewer (optional) |
