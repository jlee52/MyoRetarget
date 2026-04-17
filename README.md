# MyoRetarget

SMPL-X to musculoskeletal model motion retargeting.

Retargets human motion capture data (AMASS dataset, SMPL-X format) to musculoskeletal biomechanical models using position-dominant inverse kinematics with per-subject bone-chain scaling and joint-axis-projected posture guidance.

## Supported Models

All model assets are self-contained — no external submodules required.

| Model | Bodies | DOFs | Muscles | Description |
|---|---|---|---|---|
| **MyoLeg** | 16 | 34 | 80 | Lower-body skeleton with leg muscles (MyoSuite) |
| **MyoFullBody** | 102 | 128 | 416 | Whole-body skeleton with all muscles (MuscleMimic) |
| **MyoFullBody LegMuscle** | 102 | 128 | 80 | Whole-body skeleton with leg muscles only |

## Features

- **Joint axis projection**: SMPL-X rotations decomposed onto musculoskeletal joint axes for anatomically guided IK
- **PostureTask guidance**: per-frame joint angle targets from SMPL-X motion data (not static regularization)
- **Scapula stabilization**: high-cost PostureTask prevents scapula opening artifact
- Position-dominant IK for biomechanical models with oblique joint axes
- Adaptive per-subject bone-chain scaling from SMPL-X body shape (L/R averaged)
- **Foot target synthesis**: toes/heel from ankle + yaw-rotated rest-pose offsets (consistent foot shape)
- **Geom-based ground contact**: uses collision geometry bottom, not body origin
- **Quaternion sign continuity**: prevents SLERP discontinuities in foot orientation
- **Post-processing**: velocity clamping, Butterworth low-pass filter (4 Hz), stance-phase foot correction
- MuJoCo viewer with reference marker overlay and video recording
- **loco-mujoco integration**: trajectory converter for GPU-accelerated imitation learning via MJX
- **Self-contained assets**: all meshes and XMLs included locally

## Prerequisites

1. **SMPL-X body models** (download from https://smpl-x.is.tue.mpg.de/):
Place in `assets/body_models/smplx/` (SMPLX_NEUTRAL.pkl, etc.)

2. **AMASS motion data** (download from https://amass.is.tue.mpg.de/):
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
  --body_model_path assets/body_models

# MyoFullBody (whole body, all muscles)
python scripts/retarget.py --model myofullbody \
  --motion_file /path/to/motion.npz \
  --body_model_path assets/body_models

# MyoFullBody with leg muscles only
python scripts/retarget.py --model myofullbody_legmuscle \
  --motion_file /path/to/motion.npz \
  --body_model_path assets/body_models

# Save output
python scripts/retarget.py --model myofullbody \
  --motion_file /path/to/motion.npz \
  --body_model_path assets/body_models \
  --save_path output.pkl

# Record video
python scripts/retarget.py --model myofullbody \
  --motion_file /path/to/motion.npz \
  --body_model_path assets/body_models \
  --record_video
```

## loco-mujoco Integration

Convert retargeted motions for GPU-accelerated imitation learning:

```bash
# 1. Retarget
python scripts/retarget.py --model myofullbody \
  --motion_file motion.npz --body_model_path assets/body_models \
  --save_path output.pkl --no_viewer

# 2. Convert to loco-mujoco trajectory
python scripts/convert_to_locomujoco.py \
  --pkl_path output.pkl \
  --xml_path assets/myofullbody/myofullbody.xml \
  --output_path trajectory.npz

# 3. Visualize (CPU)
python -c "
from loco_mujoco.environments.humanoids.myofullbody import MyoFullBodyTorque
env = MyoFullBodyTorque()
env.load_trajectory(traj_path='trajectory.npz')
env.play_trajectory(n_episodes=3, n_steps_per_episode=500, render=True)
"
```

Available loco-mujoco environments (14 variants):

| Environment | Actuators | Backend |
|---|---|---|
| `MyoLegTorque` / `MyoLegMuscle` | 24 torque / 80 muscle | CPU |
| `MjxMyoLegTorque` / `MjxMyoLegMuscle` | 24 torque / 80 muscle | GPU (MJX) |
| `MyoFullBodyTorque` / `MyoFullBodyMuscle` | 82 torque / 416 muscle | CPU |
| `MjxMyoFullBodyTorque` / `MjxMyoFullBodyMuscle` | 82 torque / 416 muscle | GPU (MJX) |
| `MyoFullBodyLegMuscle` | 80 muscle (leg only) | CPU |
| `MjxMyoFullBodyLegMuscle` | 80 muscle (leg only) | GPU (MJX) |

## Python API

```python
from myoretarget import MyoLegRetargeter
from myoretarget.core.smplx_loader import load_smplx_file, get_smplx_frames

# Load motion data
smplx_data, body_model, smplx_output, height = load_smplx_file(
    "motion.npz", "assets/body_models"
)
frames, fps = get_smplx_frames(smplx_data, body_model, smplx_output)

# MyoLeg (lower body)
retargeter = MyoLegRetargeter(actual_human_height=height)
retargeter.adapt_scale_to_human(body_model, smplx_data)
result = retargeter.retarget_motion(frames, fps=fps)

# MyoFullBody (whole body)
retargeter = MyoLegRetargeter(
    xml_path="assets/myofullbody/myofullbody.xml",
    ik_config_path="myoretarget/config/smplx_to_myofullbody.json",
    actual_human_height=height,
)
retargeter.adapt_scale_to_human(body_model, smplx_data)
result = retargeter.retarget_motion(frames, fps=fps)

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
    "dof_pos":  ndarray (N, ndof),# 28 for MyoLeg, 122 for MyoFullBody
}
```

## IK Weight Configuration (MyoFullBody)

| MSK Body | SMPL-X Joint | Table 1 pos/rot | Table 2 pos/rot |
|---|---|---|---|
| pelvis | pelvis | 100 / 0 | 100 / 1 |
| torso | spine3 | 50 / 0 | 50 / 1 |
| humerus_r/l | shoulder | 200 / 0 | 200 / 1 |
| ulna_r/l | elbow | 200 / 0 | 200 / 1 |
| lunate_r/l | wrist | 200 / 0 | 200 / 1 |
| femur_r/l | hip | 100 / 0 | 100 / 1 |
| tibia_r/l | knee | 100 / 0 | 100 / 1 |
| talus_r/l | ankle | 75 / 0 | 75 / 1 |
| toes_r/l | foot (synth) | 100 / 0 | 100 / 1 |
| calcn_r/l | heel (synth) | 100 / 0 | 100 / 1 |

**Not tracked**: head/neck (landmark mismatch), clavicle (scapula stabilized via PostureTask).

## Architecture

```
MyoRetarget/
    myoretarget/
        core/
            retargeter.py              IK solver, joint axis projection, post-processing
            smplx_loader.py            SMPL-X loading, FK, quaternion continuity
            viewer.py                  MuJoCo viewer with reference overlay
        config/
            smplx_to_myoleg.json       MyoLeg IK weights
            smplx_to_myofullbody.json  MyoFullBody IK weights
    assets/                            Self-contained (no submodules needed)
        myoleg/
            myoleg.xml                 MyoLeg MuJoCo scene
            model/                     Meshes + component XMLs
        myofullbody/
            myofullbody.xml            MyoFullBody MuJoCo scene
            model/                     Meshes + component XMLs
        myofullbody_legmuscle/
            myofullbody_legmuscle.xml  Fullbody skeleton, leg muscles only
        body_models/smplx/             SMPL-X body models (user-provided)
    scripts/
        retarget.py                    CLI entry point
        convert_to_locomujoco.py       Trajectory converter for loco-mujoco
    tests/
```

See [TECHNICAL.md](TECHNICAL.md) for detailed technical documentation on the IK pipeline, joint axis projection, PostureTask configuration, scaling, and post-processing.

## Dependencies

| Package | Purpose |
|---|---|
| mujoco | Physics engine, FK, collision geometry, visualization |
| mink | Differential IK solver (FrameTask, PostureTask) |
| smplx | SMPL-X body model |
| torch | Tensor operations for SMPL-X |
| scipy | Rotation math, Butterworth filter, SLERP |
| imageio | Video recording (optional) |
