# SMPL-X to MyoLeg Motion Retargeting

This document describes the motion retargeting pipeline from SMPL-X human motion data (AMASS dataset) to the MyoLeg musculoskeletal model (MyoSuite), using the GMR (General Motion Retargeting) framework.

## Key Differences from Standard GMR (Humanoid Robot Retargeting)

Standard GMR was designed for humanoid robots (e.g., Unitree G1) where joint axes align with principal axes and body frames are world-aligned. Retargeting to MyoLeg required several fundamental adaptations:

### 1. Position-Dominant IK (vs Balanced Position/Orientation)

**Standard GMR** uses roughly balanced position and orientation weights (e.g., position=100, orientation=10 for the G1). This works because robot body frames are world-aligned, so a single per-body rotation offset can correctly map SMPL-X orientations.

**MyoLeg adaptation** uses position-dominant weights (orientation=0 for limbs in Table 1, orientation=1 in Table 2). MyoLeg has oblique joint axes inherited from OpenSim biomechanics (e.g., ankle axis `[-0.105, -0.174, 0.979]`), making rotation offset mapping unreliable. Position targets are coordinate-frame independent and let the oblique axes naturally find correct orientations.

### 2. Decoupled Torso/Pelvis Orientation (vs Same Weight)

**Standard GMR** applies similar orientation weights to both pelvis and torso, since humanoid robots have articulated waist joints that decouple them.

**MyoLeg adaptation** uses high orientation weight only on the torso (weight=50) and low on the pelvis (weight=3). MyoLeg's torso is rigidly attached to the root body (no spine joints), so torso and pelvis share the same root freejoint. Using the same `[0.5,-0.5,-0.5,-0.5]` offset on both creates a ~95 deg conflict in implied root orientation. By making the torso dominant, the root orientation follows the upper body reference closely (pitch error ~1.4 deg) without affecting lower body tracking.

### 3. Dual Foot Targets: Toes + Heel (vs Single Foot Link)

**Standard GMR** maps SMPL-X `left_foot`/`right_foot` to a single robot foot body.

**MyoLeg adaptation** uses two foot targets per side:
- **Toes** (`toes_r`/`toes_l`): mapped to SMPL-X `right_foot`/`left_foot` (ball of foot, 0.14m from ankle). Primary foot position anchor.
- **Heel** (`calcn_r`/`calcn_l`): mapped to a synthesized heel position estimated from SMPL-X ankle/foot data, using MyoLeg's rest-pose calcn offset vector. Soft constraint (weight=25) that provides a gentle pull toward correct foot orientation without dominating.

The dual targets implicitly constrain the foot to stay flatter during stance, reducing plantarflexion compared to a single-point foot target. The heel position is synthesized as `ankle_pos + calcn_offset_from_rest_pose` — an approximate but pose-independent estimate.

### 4. Root Initialization from First Frame (vs Keyframe)

**Standard GMR** starts IK from the model's default keyframe pose, which is close enough to the target for humanoid robots.

**MyoLeg adaptation** initializes the root position and orientation from the first frame's SMPL-X pelvis target. The MyoLeg keyframe has yaw=-90 deg, which can be ~87 deg away from the SMPL-X heading. The IK solver (max 10 iterations) cannot bridge this gap, getting stuck in a local minimum. First-frame initialization ensures convergence from the start.

### 5. Joint Limit Clamping (vs Standard mink Limits)

**Standard GMR** relies on mink's built-in `ConfigurationLimit` to enforce joint bounds.

**MyoLeg adaptation** adds explicit post-integration clamping. MyoLeg has joints whose valid range does not include zero (e.g., patella slide joints `[-0.041, -0.011]`, left knee translations with flipped ranges). The keyframe values for some left-leg joints are outside their own ranges (copied from right leg). Without clamping, mink raises `NotWithinConfigurationLimits` errors. Joints are also initialized to the midpoint of their range when zero is outside bounds.

### 6. Non-Uniform Weight Hierarchy (vs Uniform Limb Weights)

**Standard GMR** typically uses similar position weights across the kinematic chain.

**MyoLeg adaptation** uses a weight hierarchy optimized via systematic sweep across two AMASS motions (KIT walking, EyesJapan walking), minimizing MPJPE while keeping ankle angles near neutral:

| Body | Position Weight | Rationale |
|---|---|---|
| Ankle (talus) | **400** | Strongest — prevents plantarflexion from root drift |
| Toes | **150** | Strong — primary foot placement anchor |
| Hip (femur) | **100** | Medium — tracks upper leg position |
| Knee (tibia) | **100** | Medium — tracks lower leg position |
| Pelvis | **75** | Lower — gives IK freedom in root positioning |
| Heel (calcn) | **25** | Soft — approximate target, directional hint only |
| Torso position | **5** | Minimal — avoids pulling pelvis upward |

This hierarchy ensures the ankle/foot tracking dominates (1-4mm error) while allowing the pelvis/torso enough freedom to satisfy the orientation constraint without distorting the lower body.

### 7. Adaptive Per-Subject Bone-Chain Scaling (vs Static Scale Table)

**Standard GMR** uses a static `human_scale_table` with fixed per-body scale factors, adjusted only by a uniform height ratio (`actual_height / assumption`). Positions are scaled relative to the root, which doesn't preserve correct bone lengths across different poses.

**MyoLeg adaptation** implements bone-chain scaling in two parts:

**T-pose bone ratio computation** (`adapt_scale_to_human`): Dynamically computes per-bone scale factors from the SMPL-X body model's T-pose joint positions (determined by `betas` shape parameters), comparing parent-to-child distances against MyoLeg's rest-pose FK:
```
scale[hip->knee] = myoleg_femur_length / smplx_femur_length
scale[knee->ankle] = myoleg_tibia_length / smplx_tibia_length
...
```

**Chain-based position scaling** (`scale_human_data_chain`): Instead of scaling each body's offset from the root independently (which distorts bone lengths in non-standing poses), scales along the kinematic chain:
```
scaled_knee = scaled_hip + (knee - hip) * femur_scale
scaled_ankle = scaled_knee + (ankle - knee) * tibia_scale
```

This preserves correct bone lengths (femur=0.403m, tibia=0.400m, foot=0.138m matching MyoLeg) regardless of the pose, and adapts automatically to each AMASS subject's body proportions.

### 8. Per-Frame Ground Contact Correction (vs Global Height Offset)

**Standard GMR** applies a single global height offset after retargeting (subtract the minimum body height across all frames from the root translation).

**MyoLeg adaptation** corrects ground contact **per-frame** inside the `retarget()` method. After each frame's IK solve, it:
1. Computes the minimum Z height across all foot bodies (`calcn_r`, `calcn_l`, `toes_r`, `toes_l`)
2. Shifts the root Z so the lowest foot is at `ground_clearance` (default 5mm)
3. Updates the reference markers (`scaled_human_data`) by the same offset to keep visualization aligned

This handles both penetration and floating on a per-frame basis, adapting to any motion automatically. Enabled by `retarget.fix_ground_contact = True`.

## Performance

Evaluated on two AMASS walking motions (KIT, EyesJapan) with different subjects:

| Metric | Value |
|---|---|
| **MPJPE** | **17.5 mm** |
| Ankle position error | 1-2 mm |
| Foot (toes) position error | 3-4 mm |
| Knee position error | 22-27 mm |
| Hip position error | 25-34 mm |
| Pelvis position error | 55 mm |
| Mean ankle angle | 8.5 deg from neutral |

The ankle/foot tracking is excellent. The pelvis error is the largest, dominated by the torso orientation constraint pulling the root slightly off the target position — a structural trade-off from the rigid torso.

## Overview

```
SMPL-X NPZ (AMASS)
    |
    v
load_smplx_file() + get_smplx_data_offline_fast()   [load & FPS align]
    |
    v
adapt_scale_to_human(body_model, smplx_data)         [per-subject bone-chain scaling]
    |
    v
retarget() per frame:                                 [IK solve]
    1. bone-chain scale & offset human data
    2. synthesize heel targets from ankle/foot
    3. two-phase differential IK (mink)
    4. joint limit clamping
    5. per-frame ground contact correction
    6. update reference markers
    |
    v
joint trajectories (pkl)
```

The MyoLeg model is used as-is with all muscles, tendons, and biological components intact. The IK solver (mink) operates on the kinematic chain and ignores muscle actuators.

## Quick Start

```bash
source /home/jlee52/.venv/gait_twin/bin/activate
cd /home/jlee52/research_ws/gait_twin/GMR

# Visualize
python scripts/smplx_to_robot.py --robot myoleg \
  --motion_file assets/amass/KIT/8/WalkInClockwiseCircle03_stageii.npz

# Save output
python scripts/smplx_to_robot.py --robot myoleg \
  --motion_file assets/amass/KIT/8/WalkInClockwiseCircle03_stageii.npz \
  --save_path output.pkl

# Record video (1920x1080)
python scripts/smplx_to_robot.py --robot myoleg \
  --motion_file assets/amass/KIT/8/WalkInClockwiseCircle03_stageii.npz \
  --record_video
```

## Files

| File | Purpose |
|------|---------|
| `assets/myoleg/myoleg_mocap.xml` | Standalone MyoLeg MuJoCo model (no game elements) |
| `general_motion_retargeting/ik_configs/smplx_to_myoleg.json` | IK configuration: joint mapping, weights, offsets |
| `general_motion_retargeting/params.py` | Registry entries for myoleg target |
| `scripts/smplx_to_robot.py` | Entry script (use `--robot myoleg`) |
| `DOC_MYOLEG.md` | This document |

## Pipeline Details

### 1. SMPL-X Data Loading

`load_smplx_file()` loads an AMASS NPZ file containing `pose_body`, `betas`, `root_orient`, `trans`, and computes the human height from shape parameters. Auto-detects `.npz` vs `.pkl` body model format.

`get_smplx_data_offline_fast()` aligns the motion to the target FPS (30 Hz) using SLERP interpolation for rotations, and outputs a list of per-frame dictionaries:

```python
human_data = {
    "pelvis": (position_xyz, quaternion_wxyz),
    "left_hip": (position_xyz, quaternion_wxyz),
    ...  # 22 SMPL-X body joints
}
```

Positions are in Z-up world frame. Orientations are in SMPL-X body convention (Y-up based, ~90 deg roll offset from Z-up world).

### 2. Adaptive Bone-Chain Scaling

`adapt_scale_to_human(body_model, smplx_data)` computes per-bone scale factors from the subject's SMPL-X T-pose:

1. Runs the SMPL-X body model at T-pose with the subject's `betas` shape parameters
2. Computes parent-to-child bone lengths along the kinematic chain
3. Compares to MyoLeg's rest-pose segment lengths via FK
4. Stores `scale = myoleg_length / smplx_length` per chain link
5. Stores the MyoLeg calcn offset vector for heel target synthesis

During retargeting, `scale_human_data_chain()` applies these scales along the kinematic chain (parent-to-child), preserving correct bone lengths in any pose.

### 3. IK Configuration

#### Joint Mapping (SMPL-X to MyoLeg)

| SMPL-X Joint | MyoLeg Body | Role |
|---|---|---|
| `pelvis` | `pelvis` | Root anchor (position + light orientation) |
| `right_hip` / `left_hip` | `femur_r` / `femur_l` | Hip tracking |
| `right_knee` / `left_knee` | `tibia_r` / `tibia_l` | Knee tracking |
| `right_ankle` / `left_ankle` | `talus_r` / `talus_l` | Ankle tracking (highest weight) |
| `right_foot` / `left_foot` | `toes_r` / `toes_l` | Foot position anchor |
| synthesized `right_heel` / `left_heel` | `calcn_r` / `calcn_l` | Heel position (soft constraint) |
| `spine3` | `torso` | Upper body orientation driver |

#### Current Weight Configuration

| Body | Table 1 (pos/rot) | Table 2 (pos/rot) | Notes |
|---|---|---|---|
| pelvis | 75 / 3 | 75 / 3 | Low orientation to avoid root DOF conflict |
| femur (hip) | 100 / 0 | 100 / 1 | Position-dominant |
| tibia (knee) | 100 / 0 | 100 / 1 | Position-dominant |
| talus (ankle) | 400 / 0 | 400 / 1 | Strongest — prevents plantarflexion |
| toes (foot) | 150 / 0 | 150 / 1 | Strong foot placement |
| calcn (heel) | 25 / 0 | 25 / 1 | Soft directional hint |
| torso | 5 / 50 | 5 / 50 | High orientation, minimal position |

#### Rotation Offset

All bodies use `[0.5, -0.5, -0.5, -0.5]` (wxyz). This quaternion maps SMPL-X axes as: X(right)->Z, Y(up)->X, Z(forward)->Y. It converts the body orientation convention for the IK solver.

#### Scale Factors

Base values are all 1.0 in the config file. At runtime, `adapt_scale_to_human()` overrides them with per-bone-chain ratios computed from the SMPL-X T-pose.

### 4. IK Solving (`motion_retarget.py`)

#### Per-Frame Processing

For each frame, `retarget()` performs:

1. **Bone-chain scaling:** Scales SMPL-X positions along the kinematic chain (pelvis->hip->knee->ankle->foot) using per-bone ratios, preserving correct segment lengths. Also synthesizes heel targets from ankle position + MyoLeg calcn rest-pose offset.

2. **Root initialization (first frame only):** Sets root position/orientation from the SMPL-X pelvis target to ensure IK convergence.

3. **Joint limit clamping:** After each `integrate_inplace()` call, joints are clamped to valid ranges. Joints with non-zero-inclusive ranges are initialized to their midpoint at setup.

4. **Two-phase IK:** Table 1 establishes the gross pose (position-only for limbs, strong torso orientation). Table 2 refines with soft orientation hints on all bodies. Each phase iterates up to 10 times until convergence (error < 0.001).

5. **Ground contact correction:** Computes the minimum foot body height and shifts root Z so the lowest foot is at 5mm above ground. Updates reference markers by the same offset for visualization alignment.

### 5. Output Format

```python
{
    "fps": 30,
    "root_pos": ndarray (N, 3),      # pelvis XYZ position
    "root_rot": ndarray (N, 4),      # root quaternion (xyzw, scalar-last)
    "dof_pos": ndarray (N, 28),      # 28 joint angles per frame
    "local_body_pos": None,
    "link_body_list": None,
}
```

DOF order (28 joints): for each leg (R then L): hip_flexion, hip_adduction, hip_rotation, knee_translation2, knee_translation1, knee_angle, knee_rotation2, knee_rotation3, ankle_angle, subtalar_angle, mtp_angle, patella_beta_translation2, patella_beta_translation1, patella_beta_rotation1.

## MyoLeg Model

### Model File (`myoleg_mocap.xml`)

A standalone scene including the full MyoLeg model from MyoSuite's simhive submodule. All muscles (80 actuators), tendons, and biological components are preserved. 1920x1080 offscreen rendering enabled for video recording.

**Prerequisite:** The myosuite simhive submodule must be populated:
```bash
cd /home/jlee52/research_ws/gait_twin/myosuite
git submodule update --init myosuite/simhive/myo_sim
```

### Kinematic Structure

- **Root:** freejoint (6 DOF)
- **Torso:** rigid body, child of root, no joints (orientation = root orientation)
- **Pelvis:** child of root, body-local `quat=[0.707, 0.707, 0, 0]` (Rx+90)
- **Per leg (14 joints):**
  - Hip: 3 hinge joints (flexion, adduction, rotation) - principal axes
  - Knee (tibia): 2 slide + 1 hinge + 2 rotation = 5 joints (oblique axes)
  - Ankle: 1 hinge (oblique axis `[-0.105, -0.174, 0.979]`)
  - Subtalar: 1 hinge (oblique axis `[0.787, 0.605, -0.121]`)
  - MTP (toe): 1 hinge (oblique axis `[0.581, 0, -0.814]`)
  - Patella: 2 slide + 1 hinge = 3 joints (dead-end branch, not in foot chain)

### Structural Differences from Humanoid Robots

| Aspect | Humanoid Robot (G1) | MyoLeg |
|---|---|---|
| Joint axes | Principal (X, Y, Z) | Oblique (biomechanical) |
| Body frames | World-aligned | Rotated (pelvis Rx+90) |
| Knee | 1 hinge | 5 DOFs (hinge + slides + rotations) |
| Ankle | 1-2 hinges on principal axes | 1 hinge on oblique axis |
| Actuators | Position motors | 80 muscles + tendons |
| Torso | Articulated (waist joints) | Rigid (no spine joints) |
| Torso-pelvis coupling | Decoupled by waist joints | Coupled via shared root freejoint |

These differences drive all the adaptations described above.

## Tuning Guide

### Weight Optimization

Weights were optimized via systematic sweep over pelvis, hip, knee, ankle, toes, heel, and torso position weights, evaluated on two AMASS walking motions using MPJPE and mean ankle angle as metrics. Key findings:

- **Ankle (talus) weight is most impactful.** 200->400 significantly reduces plantarflexion bias. The ankle joint has the strongest position constraint because it anchors the foot chain to the leg.
- **Torso position weight should be minimal (5).** Higher values pull the pelvis upward, extending the leg and forcing ankle plantarflexion. The torso orientation weight (50) is sufficient to control upper body pose.
- **Pelvis weight moderately low (75).** Gives the IK solver freedom in root positioning while still tracking the pelvis target.
- **Heel (calcn) weight should be soft (25).** The synthesized heel target is approximate. High weights force the IK to match an inaccurate position, degrading ankle angles.
- **Hip and knee weights equal (100).** Lower values (50) slightly increase MPJPE; higher values don't improve further.

### Ground Contact

The per-frame ground contact correction (`fix_ground_contact = True`) automatically handles both penetration and floating for any motion. The `_ground_contact_clearance` parameter (default 5mm) controls the minimum foot-to-ground distance.

### Scale Factors

The adaptive bone-chain scaling (`adapt_scale_to_human()`) automatically computes per-bone scales from each subject's SMPL-X body shape. No manual tuning of `human_scale_table` is needed for different subjects. The base values in the config (all 1.0) serve as fallbacks if adaptive scaling is not called.
