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
            xml_path = str(_ASSET_DIR / "myoleg" / "myoleg_mocap.xml")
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
        self.scaled_human_data = {}

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_configuration(self):
        """Create mink Configuration and IK tasks from the config."""
        self.configuration = mink.Configuration(self.model)

        # Initialize joints to midpoint when zero is outside their range
        for i in range(self.model.njnt):
            if self.model.jnt_limited[i]:
                lo, hi = self.model.jnt_range[i]
                qadr = self.model.jnt_qposadr[i]
                if lo > 0 or hi < 0:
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
            ("right_ankle",  "right_foot",     8, 11, "talus_r",   "toes_r"),
            ("pelvis",       "left_hip",       0,  1, "pelvis",    "femur_l"),
            ("left_hip",     "left_knee",      1,  4, "femur_l",   "tibia_l"),
            ("left_knee",    "left_ankle",     4,  7, "tibia_l",   "talus_l"),
            ("left_ankle",   "left_foot",      7, 10, "talus_l",   "toes_l"),
        ]

        # Spine: only scale pelvis->spine3(torso) and spine3->head
        # Don't chain-scale intermediate spine joints (spine1/spine2)
        # because SMPL-X spine segments don't correspond to individual lumbar levels.
        # Intermediate spine targets use fallback (root-offset) scaling.
        spine_links = [
            ("pelvis",  "spine3",  0,  9, "pelvis",  "torso"),
            ("spine3",  "head",    9, 15, "torso",   "head"),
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

        # Store calcn offsets for heel synthesis
        self._calcn_offset_r = body_pos("calcn_r") - body_pos("talus_r")
        self._calcn_offset_l = body_pos("calcn_l") - body_pos("talus_l")

        # Build kinematic chains
        self._bone_chains = [
            ["pelvis", "right_hip", "right_knee", "right_ankle", "right_foot"],
            ["pelvis", "left_hip", "left_knee", "left_ankle", "left_foot"],
        ]
        # Add spine chain if robot has spine bodies
        if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "torso") >= 0:
            self._bone_chains.append(
                ["pelvis", "spine3", "head"]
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
                scaled_child_pos = scaled[parent_name][0] + bone_vector * bone_scale
                scaled[child_name] = (scaled_child_pos, human_data[child_name][1])

        # Fallback for remaining bodies not in any chain
        for body_name in human_data:
            if body_name not in scaled and body_name in self.human_scale_table:
                offset = (human_data[body_name][0] - root_pos) * self.human_scale_table[body_name]
                scaled[body_name] = (offset + scaled_root_pos, human_data[body_name][1])

        # Synthesize heel targets
        for side, ankle_name, heel_name, calcn_offset in [
            ("r", "right_ankle", "right_heel", self._calcn_offset_r),
            ("l", "left_ankle", "left_heel", self._calcn_offset_l),
        ]:
            if ankle_name in scaled:
                heel_pos = scaled[ankle_name][0] + calcn_offset
                scaled[heel_name] = (heel_pos, scaled[ankle_name][1])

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
        # Convert to numpy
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

    def retarget_motion(self, frames: list) -> dict:
        """Retarget a full motion sequence.

        Args:
            frames: list of per-frame human_data dicts.

        Returns:
            dict with keys: fps, root_pos, root_rot, dof_pos
        """
        qpos_list = []
        for frame in frames:
            qpos = self.retarget(frame)
            qpos_list.append(qpos)

        root_pos = np.array([q[:3] for q in qpos_list])
        root_rot = np.array([q[3:7][[1, 2, 3, 0]] for q in qpos_list])  # wxyz -> xyzw
        dof_pos = np.array([q[7:] for q in qpos_list])

        return {
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
        }
