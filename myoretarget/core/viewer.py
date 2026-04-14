"""MuJoCo-based visualization for retargeted motion.

Provides a viewer that displays the MyoLeg model tracking reference markers.
Supports video recording with reference overlay.
"""

import os
import time

import imageio
import mujoco as mj
import mujoco.viewer as mjv
import numpy as np
from scipy.spatial.transform import Rotation as R


def _draw_frame_to_scene(pos, mat, scene, size, pos_offset=np.zeros(3)):
    """Draw RGB coordinate axes into an MjvScene."""
    rgba_list = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]
    fix = np.eye(3)
    for i in range(3):
        n = scene.ngeom
        if n >= scene.maxgeom:
            break
        geom = scene.geoms[n]
        mj.mjv_initGeom(
            geom,
            type=mj.mjtGeom.mjGEOM_ARROW,
            size=[0.01, 0.01, 0.01],
            pos=pos + pos_offset,
            mat=mat.flatten(),
            rgba=rgba_list[i],
        )
        mj.mjv_connector(
            scene.geoms[n],
            type=mj.mjtGeom.mjGEOM_ARROW,
            width=0.005,
            from_=pos + pos_offset,
            to=pos + pos_offset + size * (mat @ fix)[:, i],
        )
        scene.ngeom += 1


class RetargetViewer:
    """Viewer for MyoLeg retargeted motion with reference marker overlay."""

    def __init__(
        self,
        xml_path: str,
        motion_fps: float = 30,
        cam_distance: float = 5.0,
        record_video: bool = False,
        video_path: str = None,
        video_width: int = 1920,
        video_height: int = 1080,
    ):
        self.model = mj.MjModel.from_xml_path(xml_path)
        self.data = mj.MjData(self.model)
        self.cam_distance = cam_distance
        self.motion_fps = motion_fps
        self.record_video = record_video
        mj.mj_step(self.model, self.data)

        # Ensure offscreen buffer is large enough for video
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, video_width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, video_height)

        # Clean up scene: remove skybox, set plain floor, neutral lighting
        for i in range(self.model.ntex):
            name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_TEXTURE, i)
            if name and "sky" in name.lower():
                tex_adr = self.model.tex_adr[i]
                tex_size = (self.model.tex_height[i] * self.model.tex_width[i] *
                            (6 if self.model.tex_type[i] == mj.mjtTexture.mjTEXTURE_SKYBOX else 3))
                self.model.tex_data[tex_adr:tex_adr + tex_size] = 200

        # Set floor to plain color (remove checker texture)
        for i in range(self.model.ngeom):
            name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_GEOM, i)
            if name and name == "floor":
                self.model.geom_rgba[i] = [0.75, 0.82, 0.85, 1.0]
                self.model.geom_matid[i] = -1  # remove material (texture)

        # Match myoleg_mocap visual style
        self.model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
        self.model.vis.headlight.diffuse[:] = [0.5, 0.5, 0.5]
        self.model.vis.headlight.specular[:] = [0.5, 0.5, 0.5]
        self.model.vis.rgba.haze[:] = [1.0, 1.0, 1.0, 1.0]
        self.model.vis.rgba.fog[:] = [0.0, 0.0, 0.0, 0.0]
        self.model.vis.map.fogstart = 100.0
        self.model.vis.map.fogend = 200.0

        self.viewer = mjv.launch_passive(
            model=self.model,
            data=self.data,
            show_left_ui=False,
            show_right_ui=False,
        )

        if self.record_video:
            assert video_path is not None
            video_dir = os.path.dirname(video_path)
            if video_dir:
                os.makedirs(video_dir, exist_ok=True)
            self.video_path = video_path
            self.mp4_writer = imageio.get_writer(video_path, fps=motion_fps)
            self.renderer = mj.Renderer(self.model, height=video_height, width=video_width)
            print(f"[MyoRetarget] Recording to {video_path}")

        self._last_time = time.time()

    def step(
        self,
        root_pos,
        root_rot,
        dof_pos,
        human_motion_data=None,
        human_point_scale=0.15,
        rate_limit=False,
        follow_camera=True,
    ):
        """Update the viewer with one frame of retargeted motion."""
        self.data.qpos[:3] = root_pos
        self.data.qpos[3:7] = root_rot
        self.data.qpos[7:] = dof_pos
        mj.mj_forward(self.model, self.data)

        if follow_camera:
            # Find pelvis body
            pelvis_id = -1
            for i in range(self.model.nbody):
                name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, i)
                if name == "pelvis":
                    pelvis_id = i
                    break
            if pelvis_id >= 0:
                lookat = self.data.xpos[pelvis_id].copy()
                lookat[2] = 0.9  # Fixed vertical height
                self.viewer.cam.lookat = lookat
            self.viewer.cam.distance = self.cam_distance
            self.viewer.cam.elevation = -10

        # Draw reference markers
        if human_motion_data is not None:
            self.viewer.user_scn.ngeom = 0
            for body_name, (pos, rot) in human_motion_data.items():
                mat = R.from_quat(rot, scalar_first=True).as_matrix()
                _draw_frame_to_scene(pos, mat, self.viewer.user_scn, human_point_scale)

        self.viewer.sync()

        if rate_limit:
            target_dt = 1.0 / self.motion_fps
            elapsed = time.time() - self._last_time
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
            self._last_time = time.time()

        if self.record_video:
            self.renderer.update_scene(self.data, camera=self.viewer.cam)
            if human_motion_data is not None:
                for body_name, (pos, rot) in human_motion_data.items():
                    mat = R.from_quat(rot, scalar_first=True).as_matrix()
                    _draw_frame_to_scene(pos, mat, self.renderer.scene, human_point_scale)
            img = self.renderer.render()
            self.mp4_writer.append_data(img)

    def close(self):
        """Close the viewer and finalize video."""
        self.viewer.close()
        time.sleep(0.5)
        if self.record_video:
            self.mp4_writer.close()
            print(f"[MyoRetarget] Video saved to {self.video_path}")
