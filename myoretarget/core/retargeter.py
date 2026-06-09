"""MyoLeg-specific motion retargeter built on GMR.

This module wraps GMR's GeneralMotionRetargeting with adaptations for MyoLeg's
biomechanical model: bone-chain scaling, ground contact correction, heel
synthesis, and joint limit clamping for non-standard joint ranges.
"""

import json
import pathlib

import mink
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

_HERE = pathlib.Path(__file__).parent
_CONFIG_DIR = _HERE / ".." / "config"
_ASSET_DIR = _HERE / ".." / ".." / "assets"


class MyoLegRetargeter:
    """Retargets SMPL-X motion data to the MyoLeg musculoskeletal model.

    Uses GMR's differential IK (mink) engine with MyoLeg-specific adaptations:
      - Position-dominant IK weights (oblique joint axes)
      - Bone-chain scaling (preserves segment lengths per subject)
      - Per-frame ground contact correction (prevents penetration)
      - Dual foot targets (toes + synthesized heel)
      - Joint limit clamping (non-zero-inclusive ranges)
      - First-frame root initialization
    """

    def __init__(
        self,
        xml_path: str = None,
        ik_config_path: str = None,
        actual_human_height: float = None,
        solver: str = "daqp",
        damping: float = 5e-1,
        verbose: bool = True,
    ):
        # Resolve paths
        if xml_path is None:
            xml_path = str(_ASSET_DIR / "myoleg" / "myoleg.xml")
        if ik_config_path is None:
            ik_config_path = str(_CONFIG_DIR / "smplx_to_myoleg.json")

        # Load robot model
        self.xml_path = xml_path
        self.model = mj.MjModel.from_xml_path(xml_path)
        if verbose:
            print(f"[MyoRetarget] Model: {xml_path}")
            print(f"[MyoRetarget] Bodies: {self.model.nbody}, "
                  f"Joints: {self.model.njnt}, DOFs: {self.model.nv}, "
                  f"Actuators: {self.model.nu}")

        # Load IK config
        with open(ik_config_path) as f:
            ik_config = json.load(f)
        if verbose:
            print(f"[MyoRetarget] IK config: {ik_config_path}")

        # Height-based scale ratio
        if actual_human_height is not None:
            ratio = actual_human_height / ik_config["human_height_assumption"]
        else:
            ratio = 1.0
        for key in ik_config["human_scale_table"]:
            ik_config["human_scale_table"][key] *= ratio

        # Store config
        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = ik_config["human_scale_table"]
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])

        self.max_iter = 10
        self.solver = solver
        self.damping = damping

        # IK task storage
        self.human_body_to_task1 = {}
        self.human_body_to_task2 = {}
        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}
        self.tasks1 = []
        self.tasks2 = []

        # IK limits
        self.ik_limits = [mink.ConfigurationLimit(self.model)]

        # Setup IK configuration
        self._setup_configuration()

        # MyoLeg-specific state
        self.ground_offset = 0.0
        self._first_frame = True
        self.fix_ground_contact = True
        self._ground_contact_clearance = 0.005
        self._foot_body_ids = []
        self._use_chain_scaling = False
        self._bone_scales = {}
        self._bone_chains = []
        self._rest_bone_vectors = {}
        self.scaled_human_data = {}

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_configuration(self):
        """Create mink Configuration and IK tasks from the config."""
        self.configuration = mink.Configuration(self.model)

        # Initialize joints when zero is outside their range.
        # Scapula joints initialized to range minimum (closed position)
        # to prevent the "opened scapula" artifact. Other joints use midpoint.
        _SCAPULA_PATTERNS = {"sternoclavicular", "acromioclavicular", "unrotscap"}
        for i in range(self.model.njnt):
            if self.model.jnt_limited[i]:
                lo, hi = self.model.jnt_range[i]
                qadr = self.model.jnt_qposadr[i]
                if lo > 0 or hi < 0:
                    name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, i)
                    if name and any(p in name for p in _SCAPULA_PATTERNS):
                        # Scapula: use the end closer to zero (closed position)
                        self.configuration.data.qpos[qadr] = lo if abs(lo) < abs(hi) else hi
                    else:
                        self.configuration.data.qpos[qadr] = (lo + hi) / 2.0
        mj.mj_forward(self.model, self.configuration.data)

        # Build IK tasks from match tables
        for table, tasks, body_map, pos_off, rot_off in [
            (self.ik_match_table1, self.tasks1,
             self.human_body_to_task1, self.pos_offsets1, self.rot_offsets1),
            (self.ik_match_table2, self.tasks2,
             self.human_body_to_task2, self.pos_offsets2, self.rot_offsets2),
        ]:
            for frame_name, entry in table.items():
                body_name, pos_w, rot_w, pos_offset, rot_offset = entry
                if pos_w != 0 or rot_w != 0:
                    task = mink.FrameTask(
                        frame_name=frame_name,
                        frame_type="body",
                        position_cost=pos_w,
                        orientation_cost=rot_w,
                        lm_damping=1,
                    )
                    body_map[body_name] = task
                    pos_off[body_name] = np.array(pos_offset) - self.ground
                    rot_off[body_name] = R.from_quat(rot_offset, scalar_first=True)
                    tasks.append(task)

        # Build SMPL-X → musculoskeletal joint angle mapping
        # Maps SMPL-X local rotation (axis-angle) to specific joint DOFs
        # by projecting onto the musculoskeletal model's joint axes.
        self._joint_angle_map = self._build_joint_angle_map()

        # PostureTask: SMPL-X joint angle targets on mapped joints,
        # stabilization cost on unmapped joints to prevent drift/spikes.
        # Root freejoint gets high cost for pelvis accuracy.
        posture_cost = np.ones(self.model.nv) * 1.0  # baseline for all
        posture_cost[:6] = 20.0  # root translation + rotation

        # Higher cost on scapula/shoulder phantom joints to prevent
        # abnormal opening — these have many DOFs with no SMPL-X mapping.
        _STABILIZE_PATTERNS = {
            "sternoclavicular": 100.0,
            "acromioclavicular": 100.0,
            "unrotscap": 100.0,
            "unrothum": 20.0,
            "mtp_angle": 50.0,   # no SMPL-X toe joint — keep flat
        }
        for i in range(self.model.njnt):
            name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, i)
            if not name or self.model.jnt_type[i] == 0:
                continue
            vadr = self.model.jnt_dofadr[i]
            for pattern, cost in _STABILIZE_PATTERNS.items():
                if pattern in name:
                    posture_cost[vadr] = cost
                    break

        # SMPL-X mapped joints get their own cost
        _JOINT_POSTURE_COST = 5.0
        for _, dof_entries in self._joint_angle_map:
            for qadr, _, jname in dof_entries:
                jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    vadr = self.model.jnt_dofadr[jid]
                    posture_cost[vadr] = _JOINT_POSTURE_COST
        self._posture_task = mink.PostureTask(self.model, cost=posture_cost)
        self._posture_task.set_target_from_configuration(self.configuration)
        self.tasks1.append(self._posture_task)
        self.tasks2.append(self._posture_task)

    # ------------------------------------------------------------------
    # SMPL-X → musculoskeletal joint angle mapping
    # ------------------------------------------------------------------

    def _build_joint_angle_map(self):
        """Build mapping from SMPL-X joint rotations to musculoskeletal DOFs.

        For each SMPL-X joint, defines which musculoskeletal joints it maps to
        and how to project the SMPL-X axis-angle rotation onto each joint axis.

        Returns:
            List of (smplx_joint_name, [(mujoco_joint_qadr, mujoco_joint_axis, sign)])
        """
        # SMPL-X joint → list of musculoskeletal joints
        # SMPL-X uses local rotations in parent body frame
        # We project onto each musculoskeletal joint's axis
        _SMPLX_TO_MSK = {
            # Lower body
            "right_hip": ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r"],
            "left_hip": ["hip_flexion_l", "hip_adduction_l", "hip_rotation_l"],
            "right_knee": ["knee_angle_r"],
            "left_knee": ["knee_angle_l"],
            "right_ankle": ["ankle_angle_r", "subtalar_angle_r"],
            "left_ankle": ["ankle_angle_l", "subtalar_angle_l"],
            # Upper body
            "right_shoulder": ["shoulder_elv_r", "shoulder_rot_r"],
            "left_shoulder": ["shoulder_elv_l", "shoulder_rot_l"],
            "right_elbow": ["elbow_flex_r", "pro_sup_r"],
            "left_elbow": ["elbow_flex_l", "pro_sup_l"],
            "right_wrist": ["flexion_r", "deviation_r"],
            "left_wrist": ["flexion_l", "deviation_l"],
        }

        # Filter to joints that exist in the model

        joint_map = []
        for smplx_name, msk_joints in _SMPLX_TO_MSK.items():
            dof_entries = []
            for jname in msk_joints:
                jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, jname)
                if jid < 0:
                    continue
                qadr = self.model.jnt_qposadr[jid]
                axis = self.model.jnt_axis[jid].copy()
                dof_entries.append((qadr, axis, jname))
            if dof_entries:
                joint_map.append((smplx_name, dof_entries))

        return joint_map

    # SMPL-X body frame → MSK body frame rotation matrix
    # SMPL-X: X=lateral, Y=up, Z=frontal
    # MSK:    X=frontal, Y=up, Z=lateral
    # Mapping: SMPLX_X → MSK_Z, SMPLX_Y → MSK_Y, SMPLX_Z → MSK_X
    _SMPLX_TO_MSK_FRAME = np.array([
        [0, 0, 1],  # MSK X (frontal) = SMPLX Z
        [0, 1, 0],  # MSK Y (up) = SMPLX Y
        [1, 0, 0],  # MSK Z (lateral) = SMPLX X
    ], dtype=float)

    def _compute_joint_angles_from_smplx(self, human_data):
        """Decompose SMPL-X local rotations onto musculoskeletal joint axes.

        SMPL-X axis-angle is in the SMPL-X body frame (X=lateral, Y=up, Z=frontal).
        Musculoskeletal joint axes are in the MSK body frame (X=frontal, Y=up, Z=lateral).
        We remap the SMPL-X rotation into the MSK frame before projecting.

        Args:
            human_data: dict of {joint_name: (pos, quat, local_rotvec)}

        Returns:
            dict of {qadr: target_angle} for joints with valid projections.
        """
        joint_targets = {}

        for smplx_name, dof_entries in self._joint_angle_map:
            if smplx_name not in human_data:
                continue
            entry = human_data[smplx_name]
            if len(entry) < 3:
                continue
            local_rotvec = np.asarray(entry[2])
            angle_magnitude = np.linalg.norm(local_rotvec)
            if angle_magnitude < 1e-8:
                for qadr, axis, jname in dof_entries:
                    joint_targets[qadr] = 0.0
                continue

            # Remap SMPL-X axis-angle into MSK body frame
            msk_rotvec = self._SMPLX_TO_MSK_FRAME @ local_rotvec
            msk_axis = msk_rotvec / angle_magnitude

            for qadr, joint_axis, jname in dof_entries:
                # Project remapped rotation onto the musculoskeletal joint axis
                projection = np.dot(msk_axis, joint_axis)
                target_angle = projection * angle_magnitude

                # Clamp to joint limits
                jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0 and self.model.jnt_limited[jid]:
                    lo, hi = self.model.jnt_range[jid]
                    target_angle = np.clip(target_angle, lo, hi)

                joint_targets[qadr] = target_angle

        return joint_targets

    # ------------------------------------------------------------------
    # Adaptive bone-chain scaling
    # ------------------------------------------------------------------

    def adapt_scale_to_human(self, body_model, smplx_data):
        """Compute per-bone scale factors from the subject's SMPL-X T-pose.

        Compares SMPL-X bone lengths (from betas/shape) to MyoLeg's rest-pose
        segment lengths. Stores per-chain-link ratios for use in
        scale_human_data_chain().

        Args:
            body_model: SMPL-X body model (from smplx.create).
            smplx_data: SMPL-X data dict with 'betas' key.
        """
        import torch

        betas = smplx_data["betas"]
        if len(betas.shape) == 1:
            betas = betas.reshape(1, -1)
        n_betas = body_model.num_betas
        output = body_model(
            betas=torch.tensor(betas[:, :n_betas]).float(),
            global_orient=torch.zeros(1, 3).float(),
            body_pose=torch.zeros(1, 63).float(),
            transl=torch.zeros(1, 3).float(),
            left_hand_pose=torch.zeros(1, 45).float(),
            right_hand_pose=torch.zeros(1, 45).float(),
            jaw_pose=torch.zeros(1, 3).float(),
            leye_pose=torch.zeros(1, 3).float(),
            reye_pose=torch.zeros(1, 3).float(),
            return_full_pose=True,
        )
        joints = output.joints.detach().numpy()[0]

        # Robot rest-pose FK
        rest_data = mj.MjData(self.model)
        rest_data.qpos[:] = 0
        rest_data.qpos[3] = 1.0
        for i in range(self.model.njnt):
            if self.model.jnt_limited[i]:
                lo, hi = self.model.jnt_range[i]
                qadr = self.model.jnt_qposadr[i]
                if lo > 0 or hi < 0:
                    rest_data.qpos[qadr] = (lo + hi) / 2.0
        mj.mj_forward(self.model, rest_data)

        def body_pos(name):
            bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, name)
            return rest_data.xpos[bid].copy()

        def body_rot(name):
            bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, name)
            return rest_data.xmat[bid].reshape(3, 3).copy()

        # SMPL-X joint indices:
        #   0=pelvis, 1=left_hip, 2=right_hip, 3=spine1,
        #   4=left_knee, 5=right_knee, 6=spine2,
        #   7=left_ankle, 8=right_ankle, 9=spine3,
        #   10=left_foot, 11=right_foot, 12=neck,
        #   13=left_collar, 14=right_collar, 15=head,
        #   16=left_shoulder, 17=right_shoulder,
        #   18=left_elbow, 19=right_elbow,
        #   20=left_wrist, 21=right_wrist

        # Define chain links: (smplx_parent, smplx_child, joint_idx_parent, joint_idx_child, robot_parent, robot_child)
        chain_links = [
            # Lower body
            ("pelvis",       "right_hip",      0,  2, "pelvis",    "femur_r"),
            ("right_hip",    "right_knee",     2,  5, "femur_r",   "tibia_r"),
            ("right_knee",   "right_ankle",    5,  8, "tibia_r",   "talus_r"),
            ("pelvis",       "left_hip",       0,  1, "pelvis",    "femur_l"),
            ("left_hip",     "left_knee",      1,  4, "femur_l",   "tibia_l"),
            ("left_knee",    "left_ankle",     4,  7, "tibia_l",   "talus_l"),
        ]

        # Spine chain: pelvis→spine3(torso), spine3→neck(skull base).
        # Map SMPL-X neck (idx 12) to MSK head body — both are at skull base.
        # SMPL-X head (idx 15) is skull top, which doesn't match MSK head body.
        spine_links = [
            ("pelvis",  "spine3",  0,  9, "pelvis",  "torso"),
            ("spine3",  "neck",    9, 12, "torso",   "head"),
        ]
        for link in spine_links:
            robot_child = link[5]
            if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, robot_child) >= 0:
                chain_links.append(link)

        # Upper body links (only add if robot has these bodies)
        # SMPL-X: 16=left_shoulder, 17=right_shoulder,
        #         18=left_elbow, 19=right_elbow, 20=left_wrist, 21=right_wrist
        # Upper body links: only scale arm segments (shoulder->elbow->wrist),
        # NOT spine3->shoulder (which has very different kinematic paths in
        # SMPL-X vs MyoFullBody). Shoulder position comes from SMPL-X directly.
        upper_body_links = [
            ("right_shoulder", "right_elbow",   17, 19, "humerus_r", "ulna_r"),
            ("right_elbow",    "right_wrist",   19, 21, "ulna_r",    "lunate_r"),
            ("left_shoulder",  "left_elbow",    16, 18, "humerus_l", "ulna_l"),
            ("left_elbow",     "left_wrist",    18, 20, "ulna_l",    "lunate_l"),
        ]
        for link in upper_body_links:
            robot_child = link[5]
            if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, robot_child) >= 0:
                chain_links.append(link)

        self._bone_scales = {}
        for sp, sc, si_p, si_c, rp, rc in chain_links:
            smplx_len = np.linalg.norm(joints[si_c] - joints[si_p])
            robot_len = np.linalg.norm(body_pos(rc) - body_pos(rp))
            if smplx_len > 0.01 and robot_len > 0.01:
                scale = robot_len / smplx_len
                self._bone_scales[sc] = scale
                print(f"[MyoRetarget] Bone scale {sp}->{sc}: {scale:.4f} "
                      f"(SMPLX={smplx_len:.4f}m -> robot={robot_len:.4f}m)")

        # Store rest-pose foot offsets in WORLD frame (a flat foot) together
        # with the talus rest orientation and body id. During synthesis the
        # flat offset is rotated about Z only (keeping the foot flat on the
        # ground) to match the heading the robot foot currently has. Taking
        # the heading from the robot's own talus -- rather than the pelvis
        # yaw -- makes the foot targets self-consistent with the leg pose
        # regardless of the model's world base orientation, which is what
        # prevents the subtalar joint from saturating during turns.
        self._calcn_offset_r = body_pos("calcn_r") - body_pos("talus_r")
        self._calcn_offset_l = body_pos("calcn_l") - body_pos("talus_l")
        self._toes_offset_r = body_pos("toes_r") - body_pos("talus_r")
        self._toes_offset_l = body_pos("toes_l") - body_pos("talus_l")
        self._talus_rest_rot_r = R.from_matrix(body_rot("talus_r"))
        self._talus_rest_rot_l = R.from_matrix(body_rot("talus_l"))
        self._talus_bid_r = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "talus_r")
        self._talus_bid_l = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "talus_l")

        # Store rest-pose bone vectors for high-scale segments.
        # Used to avoid amplifying SMPL-X noise by large scale factors.
        self._rest_bone_vectors = {}
        _REST_BONE_PAIRS = [
            ("neck", "torso", "head"),      # spine3→neck maps to torso→head
            ("spine3", "pelvis", "torso"),   # pelvis→spine3 maps to pelvis→torso
        ]
        for child_name, robot_parent, robot_child in _REST_BONE_PAIRS:
            rp_bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, robot_parent)
            rc_bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, robot_child)
            if rp_bid >= 0 and rc_bid >= 0:
                self._rest_bone_vectors[child_name] = body_pos(robot_child) - body_pos(robot_parent)

        # Build kinematic chains
        self._bone_chains = [
            ["pelvis", "right_hip", "right_knee", "right_ankle"],
            ["pelvis", "left_hip", "left_knee", "left_ankle"],
        ]
        # Add spine chain if robot has spine bodies
        if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "torso") >= 0:
            self._bone_chains.append(
                ["pelvis", "spine3", "neck"]
            )
        # Add upper body chains if robot has arms
        # Shoulder position uses fallback (root-offset) scaling, then
        # elbow/wrist are chain-scaled from shoulder
        if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "humerus_r") >= 0:
            self._bone_chains.extend([
                ["right_shoulder", "right_elbow", "right_wrist"],
                ["left_shoulder", "left_elbow", "left_wrist"],
            ])

        self._use_chain_scaling = True

    # ------------------------------------------------------------------
    # Scaling
    # ------------------------------------------------------------------

    def _scale_human_data_chain(self, human_data):
        """Scale positions along kinematic chains to preserve bone lengths."""
        root_name = self.human_root_name
        root_pos, root_quat = human_data[root_name]
        root_scale = self.human_scale_table.get(root_name, 1.0)
        scaled_root_pos = root_scale * root_pos
        scaled = {root_name: (scaled_root_pos, root_quat)}

        for chain in self._bone_chains:
            # Ensure chain root is already scaled (fallback if not)
            chain_root = chain[0]
            if chain_root not in scaled and chain_root in human_data:
                if chain_root in self.human_scale_table:
                    offset = (human_data[chain_root][0] - root_pos) * self.human_scale_table[chain_root]
                    scaled[chain_root] = (offset + scaled_root_pos, human_data[chain_root][1])
                else:
                    scaled[chain_root] = (human_data[chain_root][0], human_data[chain_root][1])

            for i in range(1, len(chain)):
                parent_name = chain[i - 1]
                child_name = chain[i]
                if child_name not in human_data:
                    break
                bone_vector = human_data[child_name][0] - human_data[parent_name][0]
                bone_scale = self._bone_scales.get(child_name, 1.0)

                if bone_scale > 2.0 and child_name in self._rest_bone_vectors:
                    # For high-scale segments (e.g. neck 2.77x, spine3 0.44x):
                    # use the MSK rest-pose bone length with SMPL-X direction.
                    # This avoids amplifying SMPL-X noise by the large scale.
                    smplx_len = np.linalg.norm(bone_vector)
                    if smplx_len > 0.01:
                        smplx_dir = bone_vector / smplx_len
                        robot_len = np.linalg.norm(self._rest_bone_vectors[child_name])
                        scaled_child_pos = scaled[parent_name][0] + smplx_dir * robot_len
                    else:
                        scaled_child_pos = scaled[parent_name][0] + self._rest_bone_vectors[child_name]
                else:
                    scaled_child_pos = scaled[parent_name][0] + bone_vector * bone_scale

                scaled[child_name] = (scaled_child_pos, human_data[child_name][1])

        # Fallback for remaining bodies not in any chain
        for body_name in human_data:
            if body_name not in scaled and body_name in self.human_scale_table:
                offset = (human_data[body_name][0] - root_pos) * self.human_scale_table[body_name]
                scaled[body_name] = (offset + scaled_root_pos, human_data[body_name][1])

        # Synthesize foot targets from the ankle using the flat rest-pose
        # offset, re-aimed to the heading the robot foot currently has.
        # The heel/toe stay rigid and flat (offset rotated about world Z
        # only), but their heading follows the robot talus -- read from the
        # previous frame's solved configuration -- instead of the pelvis
        # yaw. That keeps the targets consistent with the leg pose the IK
        # actually produces, so the subtalar joint is never twisted to its
        # limit, and it behaves identically across models regardless of each
        # model's world base orientation.
        for side, ankle_name, toes_name, heel_name, toes_off, calcn_off in [
            ("r", "right_ankle", "right_foot", "right_heel",
             self._toes_offset_r, self._calcn_offset_r),
            ("l", "left_ankle", "left_foot", "left_heel",
             self._toes_offset_l, self._calcn_offset_l),
        ]:
            if ankle_name not in scaled:
                continue
            ankle_pos = scaled[ankle_name][0]
            ankle_quat = scaled[ankle_name][1]

            # Re-aim the flat foot to the robot foot's current heading.
            bid = getattr(self, f"_talus_bid_{side}", -1)
            rest_rot = getattr(self, f"_talus_rest_rot_{side}", None)
            if bid >= 0 and rest_rot is not None:
                cur_rot = R.from_matrix(
                    self.configuration.data.xmat[bid].reshape(3, 3)
                )
                # Current world heading of the foot's toe direction.
                fwd = (cur_rot * rest_rot.inv()).apply(toes_off)
                yaw_cur = np.arctan2(fwd[1], fwd[0])
                yaw_rest = np.arctan2(toes_off[1], toes_off[0])
                yaw_rot = R.from_euler('Z', yaw_cur - yaw_rest)
            else:
                yaw_rot = R.identity()

            scaled[toes_name] = (ankle_pos + yaw_rot.apply(toes_off), ankle_quat)
            scaled[heel_name] = (ankle_pos + yaw_rot.apply(calcn_off), ankle_quat)

        return scaled

    def _scale_human_data_root(self, human_data):
        """Scale positions relative to root (fallback when chain scaling is off)."""
        root_name = self.human_root_name
        root_pos, root_quat = human_data[root_name]
        scaled_root_pos = self.human_scale_table[root_name] * root_pos
        scaled = {root_name: (scaled_root_pos, root_quat)}

        for body_name in human_data:
            if body_name not in self.human_scale_table or body_name == root_name:
                continue
            offset = (human_data[body_name][0] - root_pos) * self.human_scale_table[body_name]
            scaled[body_name] = (offset + scaled_root_pos, human_data[body_name][1])

        return scaled

    # ------------------------------------------------------------------
    # Target computation
    # ------------------------------------------------------------------

    def _update_targets(self, human_data):
        """Scale, offset, and set IK targets from human data."""
        # Compute joint angle targets from local rotations (before stripping)
        joint_targets = self._compute_joint_angles_from_smplx(human_data)

        # Update PostureTask target with SMPL-X-derived joint angles
        if joint_targets:
            target_qpos = self.configuration.data.qpos.copy()
            for qadr, angle in joint_targets.items():
                target_qpos[qadr] = angle
            target_conf = mink.Configuration(self.model, target_qpos)
            self._posture_task.set_target_from_configuration(target_conf)

        # Convert to numpy (strip local_rotvec for downstream compatibility)
        for name in human_data:
            human_data[name] = [
                np.asarray(human_data[name][0]),
                np.asarray(human_data[name][1]),
            ]

        # Scale
        if self._use_chain_scaling:
            human_data = self._scale_human_data_chain(human_data)
        else:
            human_data = self._scale_human_data_root(human_data)

        # Apply rotation and position offsets
        offset_data = {}
        for body_name, (pos, quat) in human_data.items():
            if body_name not in self.rot_offsets1:
                continue
            updated_quat = (
                R.from_quat(quat, scalar_first=True)
                * self.rot_offsets1[body_name]
            ).as_quat(scalar_first=True)
            local_offset = self.pos_offsets1[body_name]
            global_offset = R.from_quat(updated_quat, scalar_first=True).apply(local_offset)
            offset_data[body_name] = [pos + global_offset, updated_quat]

        # Apply ground offset
        for body_name in offset_data:
            offset_data[body_name][0] = (
                offset_data[body_name][0] - np.array([0, 0, self.ground_offset])
            )

        self.scaled_human_data = offset_data

        # Set mink task targets
        for body_map, tasks_used in [
            (self.human_body_to_task1, self.use_ik_match_table1),
            (self.human_body_to_task2, self.use_ik_match_table2),
        ]:
            if not tasks_used:
                continue
            for body_name, task in body_map.items():
                if body_name in offset_data:
                    pos, rot = offset_data[body_name]
                    task.set_target(
                        mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos)
                    )

    # ------------------------------------------------------------------
    # Joint limit clamping
    # ------------------------------------------------------------------

    def _clamp_to_joint_limits(self):
        """Clamp qpos to joint limits after IK integration."""
        for i in range(self.model.njnt):
            if self.model.jnt_limited[i]:
                qadr = self.model.jnt_qposadr[i]
                lo, hi = self.model.jnt_range[i]
                self.configuration.data.qpos[qadr] = np.clip(
                    self.configuration.data.qpos[qadr], lo, hi
                )
        mj.mj_forward(self.model, self.configuration.data)

    # ------------------------------------------------------------------
    # Main retarget loop
    # ------------------------------------------------------------------

    def retarget(self, human_data: dict) -> np.ndarray:
        """Retarget one frame of SMPL-X data to MyoLeg joint angles.

        Args:
            human_data: dict of {joint_name: (position_xyz, quaternion_wxyz)}

        Returns:
            qpos array: [root_pos(3), root_quat_wxyz(4), dof_pos(28)]
        """
        self._update_targets(human_data)

        # First-frame root initialization
        if self._first_frame:
            root_name = self.human_root_name
            if root_name in self.scaled_human_data:
                pelvis_pos, pelvis_quat = self.scaled_human_data[root_name]
                self.configuration.data.qpos[:3] = pelvis_pos
                self.configuration.data.qpos[3:7] = pelvis_quat
                mj.mj_forward(self.model, self.configuration.data)
            self._first_frame = False

        self._clamp_to_joint_limits()

        # Phase 1: position-dominant solve
        if self.use_ik_match_table1:
            self._solve_ik(self.tasks1)

        # Phase 2: refinement with orientation hints
        if self.use_ik_match_table2:
            self._solve_ik(self.tasks2)

        # Ground contact correction (penetration only)
        if self.fix_ground_contact:
            self._correct_ground_contact()

        return self.configuration.data.qpos.copy()

    def _solve_ik(self, tasks):
        """Run iterative IK solve for a set of tasks."""
        curr_error = np.linalg.norm(
            np.concatenate([t.compute_error(self.configuration) for t in tasks])
        )
        dt = self.configuration.model.opt.timestep
        vel = mink.solve_ik(
            self.configuration, tasks, dt, self.solver, self.damping, self.ik_limits
        )
        self.configuration.integrate_inplace(vel, dt)
        self._clamp_to_joint_limits()
        next_error = np.linalg.norm(
            np.concatenate([t.compute_error(self.configuration) for t in tasks])
        )

        num_iter = 0
        while curr_error - next_error > 0.001 and num_iter < self.max_iter:
            curr_error = next_error
            dt = self.configuration.model.opt.timestep
            vel = mink.solve_ik(
                self.configuration, tasks, dt, self.solver, self.damping, self.ik_limits
            )
            self.configuration.integrate_inplace(vel, dt)
            self._clamp_to_joint_limits()
            next_error = np.linalg.norm(
                np.concatenate([t.compute_error(self.configuration) for t in tasks])
            )
            num_iter += 1

    def _correct_ground_contact(self):
        """Push root up if any foot body is below ground."""
        if not self._foot_body_ids:
            for name in ["calcn_r", "calcn_l", "toes_r", "toes_l"]:
                bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, name)
                if bid >= 0:
                    self._foot_body_ids.append(bid)

        min_foot_z = min(
            self.configuration.data.xpos[bid][2] for bid in self._foot_body_ids
        )
        if min_foot_z < self._ground_contact_clearance:
            z_correction = self._ground_contact_clearance - min_foot_z
            self.configuration.data.qpos[2] += z_correction
            mj.mj_forward(self.model, self.configuration.data)
            for body_name in self.scaled_human_data:
                pos, quat = self.scaled_human_data[body_name]
                self.scaled_human_data[body_name] = (
                    pos + np.array([0, 0, z_correction]),
                    quat,
                )

    # ------------------------------------------------------------------
    # Batch retargeting
    # ------------------------------------------------------------------

    def retarget_motion(self, frames: list, fps: float = 30.0,
                        postprocess: bool = True,
                        smooth_sigma: float = 1.0,
                        ground_clearance: float = 0.005,
                        ankle_plantar_limit_deg: float = -25.0) -> dict:
        """Retarget a full motion sequence with optional post-processing.

        Args:
            frames: list of per-frame human_data dicts.
            fps: frames per second of the motion.
            postprocess: if True, apply smoothing, ground correction, and
                ankle limit enforcement on the full sequence.
            smooth_sigma: Gaussian filter sigma (in frames) for joint angle
                smoothing. Higher = smoother but less responsive. 0 = off.
            ground_clearance: minimum foot height above ground (meters).
            ankle_plantar_limit_deg: maximum plantar flexion angle (negative
                = dorsiflexion direction in OpenSim convention). Default -25
                prevents hyper plantar flexion while allowing normal gait.

        Returns:
            dict with keys: root_pos, root_rot, dof_pos
        """
        qpos_list = []
        for frame in frames:
            qpos = self.retarget(frame)
            qpos_list.append(qpos)

        qpos_all = np.array(qpos_list)  # (N, nq)

        if postprocess:
            qpos_all = self._postprocess_motion(
                qpos_all, fps, smooth_sigma, ground_clearance,
                ankle_plantar_limit_deg,
            )

        root_pos = qpos_all[:, :3]
        root_rot = qpos_all[:, 3:7][:, [1, 2, 3, 0]]  # wxyz -> xyzw
        dof_pos = qpos_all[:, 7:]

        return {
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
        }

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    def _postprocess_motion(self, qpos_all, fps, smooth_sigma,
                            ground_clearance, ankle_plantar_limit_deg):
        """Apply post-processing to the full retargeted motion sequence.

        Steps:
            1. Velocity clamping (cap max frame-to-frame changes)
            2. Butterworth low-pass filter (remove high-frequency jitter)
            3. Quaternion smoothing for root orientation
            4. Ankle plantar flexion limit (safety clamp)
            5. Joint limit re-clamping
            6. Stance-phase ankle flattening + ground contact correction via FK
        """
        from scipy.signal import butter, filtfilt

        N, nq = qpos_all.shape
        dt = 1.0 / fps

        # --- 1. Velocity clamping ---
        # Cap frame-to-frame changes to physiological limits.
        # Prevents IK convergence failure spikes from propagating.
        max_root_vel = 1.5       # m/s (walking ~1.2 m/s)
        max_root_rot_vel = 3.0   # rad/s
        max_joint_vel = 10.0     # rad/s

        for i in range(1, N):
            # Root position
            dp = qpos_all[i, :3] - qpos_all[i-1, :3]
            speed = np.linalg.norm(dp) / dt
            if speed > max_root_vel:
                qpos_all[i, :3] = qpos_all[i-1, :3] + dp * (max_root_vel * dt / np.linalg.norm(dp))

            # Root quaternion — ensure same hemisphere then clamp
            if np.dot(qpos_all[i, 3:7], qpos_all[i-1, 3:7]) < 0:
                qpos_all[i, 3:7] = -qpos_all[i, 3:7]
            dq = qpos_all[i, 3:7] - qpos_all[i-1, 3:7]
            rot_speed = np.linalg.norm(dq) / dt
            if rot_speed > max_root_rot_vel:
                qpos_all[i, 3:7] = qpos_all[i-1, 3:7] + dq * (max_root_rot_vel * dt / np.linalg.norm(dq))
                qpos_all[i, 3:7] /= np.linalg.norm(qpos_all[i, 3:7])

            # Joint angles
            dj = qpos_all[i, 7:] - qpos_all[i-1, 7:]
            clipped = np.clip(dj / dt, -max_joint_vel, max_joint_vel) * dt
            qpos_all[i, 7:] = qpos_all[i-1, 7:] + clipped

        # --- 2. Butterworth low-pass filter ---
        # Walking is 1-2 Hz, IK noise is >5 Hz. Cutoff at 6 Hz removes
        # jitter while preserving natural motion dynamics.
        cutoff_hz = 4.0  # walking ~1-2 Hz, cut above 4 Hz
        nyquist = fps / 2.0
        if cutoff_hz < nyquist and N > 12:
            b, a = butter(2, cutoff_hz / nyquist, btype='low')

            # Root position
            for axis in range(3):
                qpos_all[:, axis] = filtfilt(b, a, qpos_all[:, axis])

            # Joint angles
            for j in range(7, nq):
                qpos_all[:, j] = filtfilt(b, a, qpos_all[:, j])

        # --- 3. Root quaternion smoothing ---
        qpos_all[:, 3:7] = self._smooth_quaternions(
            qpos_all[:, 3:7], sigma=smooth_sigma
        )

        # --- 4. Ankle plantar flexion limit (safety clamp) ---
        ankle_limit_rad = np.radians(ankle_plantar_limit_deg)
        for i in range(self.model.njnt):
            name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, i)
            if name and ("ankle_angle" in name) and ("rotation" not in name):
                qadr = self.model.jnt_qposadr[i]
                lo_orig = self.model.jnt_range[i][0]
                effective_lo = max(lo_orig, ankle_limit_rad)
                qpos_all[:, qadr] = np.clip(qpos_all[:, qadr], effective_lo, None)

        # --- 5. Re-clamp all joints to limits ---
        for i in range(self.model.njnt):
            if self.model.jnt_limited[i]:
                qadr = self.model.jnt_qposadr[i]
                lo, hi = self.model.jnt_range[i]
                qpos_all[:, qadr] = np.clip(qpos_all[:, qadr], lo, hi)

        # --- 6. Stance-phase ankle flattening + ground contact correction ---
        # When foot is near ground (stance phase), blend ankle toward neutral
        # to achieve flat foot contact. Uses FK to detect ground proximity.
        foot_ids = {}  # side -> {toes_bid, calcn_bid}
        ankle_info = {}  # side -> (qadr, subtalar_qadr)
        for side in ["r", "l"]:
            toes_bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, f"toes_{side}")
            calcn_bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, f"calcn_{side}")
            if toes_bid >= 0 and calcn_bid >= 0:
                foot_ids[side] = (toes_bid, calcn_bid)

            for j in range(self.model.njnt):
                name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, j)
                if name == f"ankle_angle_{side}":
                    lo, hi = self.model.jnt_range[j]
                    ankle_info[side] = (self.model.jnt_qposadr[j], (lo + hi) / 2.0)

        all_foot_bids = []
        for toes_bid, calcn_bid in foot_ids.values():
            all_foot_bids.extend([toes_bid, calcn_bid])

        stance_threshold = 0.04  # foot below 4cm = stance phase
        stance_blend = 0.5  # blend factor toward neutral ankle during stance

        if all_foot_bids:
            data = mj.MjData(self.model)
            for i in range(N):
                data.qpos[:] = qpos_all[i]
                mj.mj_forward(self.model, data)

                # Per-side stance ankle correction
                for side in foot_ids:
                    toes_bid, calcn_bid = foot_ids[side]
                    foot_z = min(data.xpos[toes_bid][2], data.xpos[calcn_bid][2])
                    if foot_z < stance_threshold and side in ankle_info:
                        qadr, neutral = ankle_info[side]
                        # Blend toward neutral (flat foot)
                        qpos_all[i, qadr] = (
                            (1.0 - stance_blend) * qpos_all[i, qadr]
                            + stance_blend * neutral
                        )

                # Ground contact correction (re-run FK after ankle adjustment)
                data.qpos[:] = qpos_all[i]
                mj.mj_forward(self.model, data)
                min_foot_z = min(data.xpos[bid][2] for bid in all_foot_bids)
                if min_foot_z < ground_clearance:
                    qpos_all[i, 2] += ground_clearance - min_foot_z

        return qpos_all

    @staticmethod
    def _smooth_quaternions(quats_wxyz, sigma=1.0):
        """Smooth a quaternion sequence using windowed SLERP.

        For each frame, blends neighboring quaternions with Gaussian weights.
        """
        from scipy.spatial.transform import Rotation as Rot, Slerp

        N = len(quats_wxyz)
        result = np.copy(quats_wxyz)

        # Window radius: 3*sigma captures 99.7% of the Gaussian
        radius = max(1, int(3 * sigma))

        for i in range(N):
            lo = max(0, i - radius)
            hi = min(N - 1, i + radius)

            # Gaussian weights
            indices = np.arange(lo, hi + 1)
            weights = np.exp(-0.5 * ((indices - i) / sigma) ** 2)
            weights /= weights.sum()

            # Weighted quaternion average (sign-corrected)
            q_avg = np.zeros(4)
            q_ref = quats_wxyz[i]
            for j, idx in enumerate(indices):
                q = quats_wxyz[idx]
                # Flip to same hemisphere
                if np.dot(q, q_ref) < 0:
                    q = -q
                q_avg += weights[j] * q
            q_avg /= np.linalg.norm(q_avg)
            result[i] = q_avg

        return result
