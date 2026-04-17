# MyoRetarget Technical Documentation

SMPL-X to musculoskeletal model motion retargeting pipeline. Retargets human motion capture data (AMASS dataset) to MyoLeg (MyoSuite, 34 DOFs), MyoFullBody (MuscleMimic, 128 DOFs), and MyoFullBody LegMuscle (128 DOFs, 80 leg-only muscles) using differential IK with joint-axis-projected posture guidance. All model assets are self-contained — no external submodules required.

## Pipeline Overview

```
SMPL-X NPZ (AMASS)
    |
    v
load_smplx_file()                     Load body model + motion data
    |
    v
get_smplx_frames()                    FPS alignment, global FK,
    |                                  quaternion sign continuity,
    |                                  local rotation extraction
    v
adapt_scale_to_human()                Per-subject bone-chain scaling
    |                                  from SMPL-X betas (T-pose)
    v
retarget() per frame:
    1. Joint axis projection           SMPL-X rotations -> MSK joint angles
    2. Update PostureTask target       Per-frame anatomical guidance
    3. Bone-chain scaling              Scale positions along chains
    4. Foot target synthesis           Toes/heel from ankle + yaw-rotated offsets
    5. Root initialization             First-frame pelvis alignment
    6. Two-phase IK solve              Phase 1: coarse, Phase 2: refine
    7. Joint limit clamping            Non-zero-inclusive range handling
    8. Ground contact correction       Geom-based penetration prevention
    |
    v
retarget_motion() post-processing:
    1. Velocity clamping               Cap root/joint velocity spikes
    2. Butterworth low-pass filter     Remove >4 Hz IK jitter
    3. Quaternion SLERP smoothing      Root orientation continuity
    4. Ankle plantar flexion limit     Safety clamp at -25 deg
    5. Joint limit re-clamping         Post-filter safety
    6. Stance-phase foot correction    Iterative heel/toe leveling
    7. Geom-based ground correction    Collision geometry clearance
    |
    v
Output: {root_pos (N,3), root_rot (N,4 xyzw), dof_pos (N, ndof)}
```

## 1. SMPL-X Data Loading

### `load_smplx_file(smplx_file, body_model_path)`

Loads AMASS NPZ containing `pose_body`, `betas`, `root_orient`, `trans`. Auto-detects `.npz` vs `.pkl` body model format. Returns `(smplx_data, body_model, smplx_output, human_height)`.

### `get_smplx_frames(smplx_data, body_model, smplx_output, tgt_fps=30)`

Extracts per-frame data with FPS alignment via SLERP interpolation. Each frame contains:

```python
frame[joint_name] = (position_xyz, quaternion_wxyz, local_rotvec)
```

Key processing:

- **Global FK**: chains local rotations through parent hierarchy to get world-frame orientations
- **Quaternion sign continuity**: enforces `dot(q_current, q_prev) > 0` across frames to prevent SLERP discontinuities that cause foot orientation flips mid-motion
- **Local rotation extraction**: per-joint axis-angle in parent body frame, interpolated via SLERP, used for joint axis projection

## 2. Bone-Chain Scaling

### `adapt_scale_to_human(body_model, smplx_data)`

Computes per-segment scale factors from SMPL-X T-pose (subject's `betas`):

```
scale[segment] = robot_bone_length / smplx_bone_length
```

**Chains scaled** (pelvis -> child -> ... -> end):

- Lower body: pelvis -> hip -> knee -> ankle (foot excluded from chain)
- Spine: pelvis -> spine3 (torso) -> neck (mapped to MSK head body)
- Arms: shoulder -> elbow -> wrist

**L/R symmetry**: left and right scales are averaged since the musculoskeletal model is symmetric but SMPL-X subjects can have slight asymmetry from betas.

**High-scale segments** (>2.0x): For neck (2.77x) and spine3 (0.44x), uses the MSK rest-pose bone length with SMPL-X direction instead of amplifying/compressing the SMPL-X vector. Prevents noise amplification from large scale factors.

### `_scale_human_data_chain(human_data)`

Per-frame position scaling along kinematic chains:

```
scaled_knee = scaled_hip + (knee - hip) * femur_scale
scaled_ankle = scaled_knee + (ankle - knee) * tibia_scale
```

**Foot targets** (toes + heel): synthesized from ankle position using rest-pose offsets rotated by pelvis yaw (heading). The offsets are stored in world frame and rotated only by the character's heading direction, avoiding the SMPL-X/MSK ankle orientation frame mismatch that caused toes to point laterally.

**Heel targets**: synthesized from `ankle_pos + yaw_rotated(calcn_offset)` using the MSK rest-pose talus-to-calcn vector.

## 3. Joint Axis Projection

### `_build_joint_angle_map()`

Maps SMPL-X per-joint rotations to musculoskeletal DOFs:

| SMPL-X Joint | MSK Joints |
|---|---|
| right/left_hip | hip_flexion, hip_adduction, hip_rotation |
| right/left_knee | knee_angle |
| right/left_ankle | ankle_angle, subtalar_angle |
| right/left_shoulder | shoulder_elv, shoulder_rot |
| right/left_elbow | elbow_flex, pro_sup |
| right/left_wrist | flexion, deviation |

### `_compute_joint_angles_from_smplx(human_data)`

Per-frame decomposition:

1. Extract SMPL-X local rotation (axis-angle in parent body frame)
2. Remap from SMPL-X frame `(X=lateral, Y=up, Z=frontal)` to MSK frame `(X=frontal, Y=up, Z=lateral)` via permutation matrix (X<->Z swap)
3. Project remapped rotation onto each MSK joint axis via dot product
4. Clamp to joint limits

The projected angles are set as PostureTask targets, giving the IK solver direct anatomical guidance instead of relying on body frame orientation matching.

## 4. PostureTask Configuration

The mink `PostureTask` provides joint-level cost that guides the IK solver:

| Joint Group | Cost | Purpose |
|---|---|---|
| Root freejoint (6 DOFs) | 20.0 | Pelvis position/orientation accuracy |
| sternoclavicular | 100.0 | Prevent scapula opening |
| acromioclavicular | 100.0 | Prevent scapula opening |
| unrotscap | 100.0 | Prevent scapula opening |
| unrothum (shoulder phantom) | 20.0 | Stabilize shoulder chain |
| mtp_angle (toe) | 50.0 | Keep flat (no SMPL-X toe joint) |
| SMPL-X mapped joints | 5.0 | Follow joint axis projection |
| All other joints | 1.0 | Baseline drift prevention |

**Target update**: per frame from `_compute_joint_angles_from_smplx()` for mapped joints. Unmapped joints target the initial configuration.

**Scapula initialization**: scapula joints initialized to range minimum (closed position, ~0 deg) instead of midpoint (~35 deg) to prevent the "opened scapula" artifact.

## 5. IK Weight Configuration (MyoFullBody)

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

**Not tracked**: head/neck (MSK head body = skull base, SMPL-X head = skull top; landmark mismatch), clavicle (scapula stabilized via PostureTask instead).

## 6. Per-Frame Retargeting

### `retarget(human_data)`

1. **Joint angle targets**: decompose SMPL-X rotations onto MSK axes, update PostureTask
2. **Scale & offset**: chain-based position scaling, foot synthesis with yaw rotation
3. **Root init** (first frame only): set root pos/rot from SMPL-X pelvis
4. **Phase 1 IK**: position-dominant coarse solve (+ PostureTask)
5. **Phase 2 IK**: refinement with light orientation hints (+ PostureTask)
6. **Ground correction**: geom-based (uses collision geometry bottom = `geom_xpos_z - radius`, not body origin)

Each IK phase iterates until convergence (error change < 0.001) or max 10 iterations. Joint limits enforced via explicit post-integration clamping.

## 7. Post-Processing Pipeline

### `_postprocess_motion(qpos_all, fps, ...)`

Applied to the full sequence after all frames are retargeted:

**Step 1: Velocity Clamping** - Caps frame-to-frame changes to physiological limits. Prevents IK convergence failure spikes from propagating.

- Root translation: 1.5 m/s max
- Root rotation: 3.0 rad/s max
- Joint angles: 10.0 rad/s max

**Step 2: Butterworth Low-Pass Filter** - 2nd-order Butterworth at 4 Hz cutoff. Walking dynamics are 1-2 Hz; IK jitter is >5 Hz. Applied to root position and all joint angles via `scipy.signal.filtfilt` (zero-phase).

**Step 3: Quaternion SLERP Smoothing** - Windowed weighted quaternion average for root orientation (Gaussian weights, sigma=1.0).

**Step 4: Ankle Plantar Flexion Limit** - Safety clamp at -25 deg (model limit is -40 deg).

**Step 5: Joint Limit Re-Clamping** - Re-enforce all joint limits after filtering.

**Step 6: Stance-Phase Foot Correction + Ground Contact** - Iterative (3 passes per frame):

1. Detect stance phase (foot geom Z < 5cm)
2. If heel is above toes, apply dorsiflexion correction (2 deg/cm, max 5 deg)
3. Re-run FK, shift root Z so lowest foot geom clears ground by 5mm

## 8. loco-mujoco Integration

### Trajectory Converter (`scripts/convert_to_locomujoco.py`)

Converts MyoRetarget pkl to loco-mujoco Trajectory npz:

1. Reconstruct qpos: `[root_pos(3), root_rot_wxyz(4), dof_pos(ndof)]` (quaternion xyzw->wxyz)
2. Compute qvel via `mj_differentiatePos()` (proper quaternion angular velocity)
3. Run FK per frame for body xpos/xquat
4. Build TrajectoryInfo/TrajectoryModel/TrajectoryData
5. Save as npz loadable by `Trajectory.load()`

### loco-mujoco Environments

| Environment | Actuators | Backend |
|---|---|---|
| MyoLegTorque / MyoLegMuscle | 24 / 80 | CPU |
| MjxMyoLegTorque / MjxMyoLegMuscle | 24 / 80 | GPU (MJX) |
| MyoFullBodyTorque / MyoFullBodyMuscle | 82 / 416 | CPU |
| MjxMyoFullBodyTorque / MjxMyoFullBodyMuscle | 82 / 416 | GPU (MJX) |
| MyoFullBodyLegMuscle | 80 (leg only) | CPU |
| MjxMyoFullBodyLegMuscle | 80 (leg only) | GPU (MJX) |

MJX variants: contact simplified to foot-floor pairs only, solver iterations=4/ls=8, Euler damping disabled.

MyoFullBodyLegMuscle: same 102-body skeleton as MyoFullBody but upper body muscles/tendons stripped — only 80 leg muscle actuators remain.

### Usage

```bash
# Retarget (choose: myoleg, myofullbody, myofullbody_legmuscle)
python scripts/retarget.py --model myofullbody \
  --motion_file motion.npz --body_model_path assets/body_models \
  --save_path output.pkl --no_viewer

# Convert to loco-mujoco trajectory
python scripts/convert_to_locomujoco.py \
  --pkl_path output.pkl \
  --xml_path assets/myofullbody/myofullbody.xml \
  --output_path trajectory.npz

# Visualize (CPU)
python -c "
from loco_mujoco.environments.humanoids.myofullbody import MyoFullBodyTorque
env = MyoFullBodyTorque()
env.load_trajectory(traj_path='trajectory.npz')
env.play_trajectory(n_episodes=3, n_steps_per_episode=500, render=True)
"

# GPU training (MJX)
python -c "
from loco_mujoco.environments.humanoids.myofullbody_mjx import MjxMyoFullBodyTorque
import jax
env = MjxMyoFullBodyTorque(headless=True)
env.load_trajectory(traj_path='trajectory.npz')
state = env.mjx_reset(jax.random.key(0))
state = env.mjx_step(state, jax.numpy.zeros(env.action_dim))
"
```

## 9. Key Design Decisions

### Why Position-Dominant IK

The musculoskeletal model has oblique joint axes inherited from OpenSim (e.g., ankle axis `[-0.105, -0.174, 0.979]`). A single rotation offset cannot correctly map SMPL-X orientations to all MSK body frames. Position targets are coordinate-frame independent. Joint angles are guided by the PostureTask (joint axis projection) instead.

### Why Joint Axis Projection

SMPL-X has ball joints (3 DOF each), while the MSK model has multi-joint chains with oblique axes (e.g., shoulder: 6+ joints across 4+ phantom bodies). Direct joint angle copying is impossible. Projecting SMPL-X rotations onto each MSK joint axis after frame remapping gives anatomically correct angle guidance.

### Why Yaw-Rotated Foot Offsets

The SMPL-X ankle orientation with rotation offset applied is in a different frame than the MSK ankle body. Using the full ankle orientation to rotate foot offsets places toes laterally. Using pelvis yaw only (heading direction) correctly orients the foot forward along the walking direction.

### Why Geom-Based Ground Contact

Foot collision geoms have 17-20mm radius. The body origin can be above ground while the geom bottom penetrates. Checking `geom_xpos[z] - geom_size[radius]` catches actual visual penetration.

### Why Scapula Locked

The scapula has 6 DOFs (sternoclavicular + acromioclavicular + unrotscap) with no SMPL-X mapping. If free, the IK exploits them to reach shoulder targets, causing the scapula to open unnaturally. PostureTask cost=100 and closed initialization keep the scapula anatomically closed.

### Why Quaternion Sign Continuity

SMPL-X global rotations computed from rotation matrices can produce sign flips when converting to quaternions. Without continuity enforcement, SLERP sees a 360-degree jump at the flip frame, causing sudden foot/body orientation changes mid-motion.

### Why Butterworth Instead of Gaussian

Gaussian smoothing blurs uniformly across all frequencies. Butterworth has a sharp cutoff at 4 Hz, removing IK jitter (>5 Hz) while fully preserving walking dynamics (1-2 Hz). Combined with velocity clamping (catches spikes before filtering), this produces smooth motion without losing motion detail.

## 10. Output Format

```python
{
    "fps": 30,
    "root_pos": ndarray (N, 3),      # pelvis XYZ
    "root_rot": ndarray (N, 4),      # quaternion xyzw (scalar-last)
    "dof_pos": ndarray (N, ndof),    # 28 for MyoLeg, 122 for MyoFullBody
}
```

## 11. File Structure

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
            myoleg.xml                 MyoLeg MuJoCo scene (16 bodies, 80 muscles)
            model/                     7 XMLs, 17 meshes
        myofullbody/
            myofullbody.xml            MyoFullBody scene (102 bodies, 416 muscles)
            model/                     11 XMLs, 70 meshes
        myofullbody_legmuscle/
            myofullbody_legmuscle.xml  Fullbody skeleton, leg muscles only (80 muscles)
            myotorso_assets_nomuscle.xml   Torso geometry (muscles stripped)
            myoarm_bimanual_assets_nomuscle.xml  Arm geometry (muscles stripped)
        body_models/smplx/             SMPL-X body models (user-provided)
    scripts/
        retarget.py                    CLI: --model {myoleg,myofullbody,myofullbody_legmuscle}
        convert_to_locomujoco.py       Trajectory converter for loco-mujoco
    tests/
        test_retargeter.py
        test_smplx_loader.py
```

## 12. Dependencies

| Package | Purpose |
|---|---|
| mujoco | Physics engine, FK, collision geometry |
| mink | Differential IK solver (FrameTask, PostureTask, ConfigurationLimit) |
| smplx | SMPL-X body model |
| torch | Tensor operations for SMPL-X |
| scipy | Rotation math, Butterworth filter, SLERP |
| imageio | Video recording (optional) |
