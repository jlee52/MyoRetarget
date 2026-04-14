# MyoRetarget

SMPL-X to musculoskeletal model motion retargeting.

Retargets human motion capture data (AMASS dataset, SMPL-X format) to musculoskeletal biomechanical models using position-dominant inverse kinematics with per-subject bone-chain scaling.

## Supported Models

| Model | Bodies | DOFs | Muscles | Source |
|---|---|---|---|---|
| **MyoLeg** | 16 | 34 | 80 | MyoSuite |
| **MyoFullBody** | 102 | 128 | 416 | MuscleMimic |

### Error Metrics

Evaluated on 2 AMASS walking motions (KIT dataset, 2 subjects). Weights optimized using combined score: E_g-mpjpe + 0.5*E_mpjpe + 0.3*E_vel + 0.2*E_acc.

| Metric | MyoLeg | MyoFullBody | Description |
|---|---|---|---|
| E_g-mpjpe (mm) | 52.6 | 18.5 | Global mean per joint position error |
| E_mpjpe (mm) | 75.6 | 38.7 | Root-relative mean per joint position error |
| E_vel (mm/frame) | 19.3 | 19.6 | Mean per joint velocity |
| E_acc (mm/frame^2) | 9.4 | 9.6 | Mean per joint acceleration |

MyoLeg's higher E_g-mpjpe is dominated by the pelvis/torso error (rigid torso, no spine joints). MyoFullBody benefits from the articulated spine (18 lumbar joints) and full arm chain which allows better whole-body tracking. Both models have similar velocity and acceleration profiles, indicating smooth retargeted motion.

## Features

- Position-dominant IK for biomechanical models with oblique joint axes
- Adaptive per-subject bone-chain scaling from SMPL-X body shape
- Per-frame ground contact correction (prevents penetration)
- Dual foot targets (toes + synthesized heel)
- Spine chain scaling for fullbody model
- MuJoCo viewer with reference marker overlay and video recording
- Clean rendering: black background, plain floor, no skybox/haze

## Prerequisites

1. **MyoSuite simhive** (for MyoLeg):
```bash
cd /path/to/myosuite
git submodule update --init myosuite/simhive/myo_sim
```

2. **MuscleMimic models** (for MyoFullBody):
```bash
# musclemimic_models repo should be a sibling directory
```

3. **SMPL-X body models** (download from https://smpl-x.is.tue.mpg.de/):
Place in `assets/body_models/smplx/` (SMPLX_NEUTRAL.pkl, etc.)

4. **AMASS motion data** (download from https://amass.is.tue.mpg.de/):
Any `.npz` file in SMPL-X format.

## Installation

```bash
pip install -e .

# For development:
pip install -e ".[dev]"
```

## Quick Start

```bash
# MyoLeg (lower body)
python scripts/retarget.py --model myoleg \
  --motion_file /path/to/motion.npz \
  --body_model_path /path/to/body_models

# MyoFullBody (whole body)
python scripts/retarget.py --model myofullbody \
  --motion_file /path/to/motion.npz \
  --body_model_path /path/to/body_models

# Save output
python scripts/retarget.py --model myofullbody \
  --motion_file /path/to/motion.npz \
  --body_model_path /path/to/body_models \
  --save_path output.pkl

# Record video
python scripts/retarget.py --model myofullbody \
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

# MyoLeg (lower body)
retargeter = MyoLegRetargeter(actual_human_height=height)
retargeter.adapt_scale_to_human(body_model, smplx_data)
result = retargeter.retarget_motion(frames)

# MyoFullBody (whole body)
retargeter = MyoLegRetargeter(
    xml_path="path/to/myofullbody.xml",
    ik_config_path="myoretarget/config/smplx_to_myofullbody.json",
    actual_human_height=height,
)
retargeter.adapt_scale_to_human(body_model, smplx_data)
result = retargeter.retarget_motion(frames)

# result["root_pos"]: (N, 3)
# result["root_rot"]: (N, 4) xyzw
# result["dof_pos"]:  (N, ndof)
```

## Output Format

```python
{
    "fps": 30,
    "root_pos": ndarray (N, 3),   # pelvis XYZ
    "root_rot": ndarray (N, 4),   # quaternion xyzw
    "dof_pos":  ndarray (N, ndof),# joint angles (28 for MyoLeg, 122 for MyoFullBody)
}
```

## Joint Mappings

### MyoLeg (SMPL-X to MyoSuite)

| SMPL-X | MyoLeg Body | Weight |
|---|---|---|
| pelvis | pelvis | 100 |
| spine3 | torso | 5 pos / 30 rot |
| hips | femur_l/r | 75 |
| knees | tibia_l/r | 75 |
| ankles | talus_l/r | 300 |
| feet | toes_l/r | 150 |
| heels | calcn_l/r | 25 |

### MyoFullBody (SMPL-X to MuscleMimic)

| SMPL-X | MyoFullBody Body | Weight |
|---|---|---|
| pelvis | pelvis | 100 |
| spine3 | torso | 50 |
| head | head | 50 |
| collars | clavicle_l/r | 25 |
| shoulders | humerus_l/r | 200 |
| elbows | ulna_l/r | 200 |
| wrists | lunate_l/r | 200 |
| hips | femur_l/r | 100 |
| knees | tibia_l/r | 100 |
| ankles | talus_l/r | 300 |
| feet | toes_l/r | 150 |
| heels | calcn_l/r | 25 |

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
MyoRetarget/
    myoretarget/
        core/
            retargeter.py        # MyoLegRetargeter: IK solver with biomechanical adaptations
            smplx_loader.py      # SMPL-X data loading and FPS alignment
            viewer.py            # MuJoCo viewer with reference overlay + video
        config/
            smplx_to_myoleg.json       # MyoLeg IK weights and joint mappings
            smplx_to_myofullbody.json  # MyoFullBody IK weights and joint mappings
    assets/
        myoleg/
            myoleg_mocap.xml           # Standalone MyoLeg MuJoCo scene
        myofullbody/
            myofullbody_mocap.xml      # Standalone MyoFullBody MuJoCo scene
    scripts/
        retarget.py              # CLI entry point
    tests/
        test_retargeter.py       # Retargeter tests
        test_smplx_loader.py     # SMPL-X loader tests
```

See [DOC_MYOLEG.md](DOC_MYOLEG.md) for detailed technical documentation on the MyoLeg retargeting pipeline.

## Key Adaptations from Standard GMR

This project builds on concepts from [GMR (General Motion Retargeting)](https://github.com/YanjieZe/GMR) but reimplements the IK pipeline for biomechanical models:

1. **Position-dominant IK** — oblique joint axes make rotation offsets unreliable
2. **Bone-chain scaling** — preserves segment lengths per-subject regardless of pose
3. **Per-frame ground contact** — prevents penetration without canceling jumps
4. **Dual foot targets** — toes + synthesized heel for flatter foot placement
5. **Joint limit clamping** — handles non-zero-inclusive ranges (patella joints)
6. **First-frame root initialization** — prevents IK divergence from wrong starting pose
7. **Spine chain scaling** — separate pelvis→spine3→head chain for fullbody model

## Dependencies

| Package | Purpose |
|---|---|
| mujoco | Physics engine, FK, visualization |
| mink | Differential IK solver |
| smplx | SMPL-X body model |
| torch | Tensor operations for SMPL-X |
| scipy | Rotation math (Slerp, euler) |
| imageio | Video recording (optional) |
