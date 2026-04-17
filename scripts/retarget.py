#!/usr/bin/env python3
"""Retarget SMPL-X motion data to the MyoLeg musculoskeletal model.

Usage:
    python scripts/retarget.py --motion_file <path.npz> [--save_path output.pkl] [--record_video]
"""

import argparse
import os
import pickle
import time

import numpy as np

from myoretarget import MyoLegRetargeter
from myoretarget.core.smplx_loader import load_smplx_file, get_smplx_frames
from myoretarget.core.viewer import RetargetViewer


def main():
    parser = argparse.ArgumentParser(description="SMPL-X to MyoLeg retargeting")
    parser.add_argument("--motion_file", required=True, help="Path to AMASS .npz file")
    parser.add_argument("--body_model_path", default=None,
                        help="Path to SMPL-X body models directory")
    parser.add_argument("--model", default="myoleg",
                        choices=["myoleg", "myofullbody", "myofullbody_legmuscle"],
                        help="Target model: myoleg (leg skeleton+muscles), "
                             "myofullbody (fullbody skeleton+all muscles), "
                             "myofullbody_legmuscle (fullbody skeleton+leg muscles only)")
    parser.add_argument("--xml_path", default=None, help="Path to MuJoCo XML (auto-detected from --model)")
    parser.add_argument("--ik_config_path", default=None, help="Path to IK config JSON (auto-detected from --model)")
    parser.add_argument("--save_path", default=None, help="Save retargeted motion to pickle")
    parser.add_argument("--loop", action="store_true", help="Loop the motion")
    parser.add_argument("--record_video", action="store_true", help="Record video")
    parser.add_argument("--rate_limit", action="store_true", help="Play at real-time speed")
    parser.add_argument("--no_viewer", action="store_true", help="Skip visualization")
    args = parser.parse_args()

    # Resolve body model path
    if args.body_model_path is None:
        # Try common locations
        candidates = [
            os.path.join(os.path.dirname(__file__), "..", "assets", "body_models"),
            os.path.expanduser("~/.myoretarget/body_models"),
        ]
        for c in candidates:
            if os.path.isdir(os.path.join(c, "smplx")):
                args.body_model_path = c
                break
        if args.body_model_path is None:
            raise FileNotFoundError(
                "SMPL-X body models not found. Download them and pass --body_model_path, "
                "or place them in assets/body_models/smplx/"
            )

    # Resolve model-specific paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    asset_dir = os.path.join(script_dir, "..", "assets")
    config_dir = os.path.join(script_dir, "..", "myoretarget", "config")

    model_defaults = {
        "myoleg": {
            "xml": os.path.join(asset_dir, "myoleg", "myoleg.xml"),
            "config": os.path.join(config_dir, "smplx_to_myoleg.json"),
        },
        "myofullbody": {
            "xml": os.path.join(asset_dir, "myofullbody", "myofullbody.xml"),
            "config": os.path.join(config_dir, "smplx_to_myofullbody.json"),
        },
        "myofullbody_legmuscle": {
            "xml": os.path.join(asset_dir, "myofullbody_legmuscle", "myofullbody_legmuscle.xml"),
            "config": os.path.join(config_dir, "smplx_to_myofullbody.json"),
        },
    }
    if args.xml_path is None:
        args.xml_path = model_defaults[args.model]["xml"]
    if args.ik_config_path is None:
        args.ik_config_path = model_defaults[args.model]["config"]

    # Load SMPL-X data
    print(f"Loading {args.motion_file}...")
    smplx_data, body_model, smplx_output, human_height = load_smplx_file(
        args.motion_file, args.body_model_path
    )
    frames, fps = get_smplx_frames(smplx_data, body_model, smplx_output, tgt_fps=30)
    print(f"Model: {args.model}, Subject height: {human_height:.3f}m, Frames: {len(frames)}, FPS: {fps:.1f}")

    # Initialize retargeter
    retargeter = MyoLegRetargeter(
        xml_path=args.xml_path,
        ik_config_path=args.ik_config_path,
        actual_human_height=human_height,
    )
    retargeter.adapt_scale_to_human(body_model, smplx_data)

    # Initialize viewer
    viewer = None
    if not args.no_viewer:
        video_path = None
        if args.record_video:
            os.makedirs("videos", exist_ok=True)
            basename = os.path.splitext(os.path.basename(args.motion_file))[0]
            video_path = f"videos/{args.model}_{basename}.mp4"
        viewer = RetargetViewer(
            xml_path=retargeter.xml_path,
            motion_fps=fps,
            record_video=args.record_video,
            video_path=video_path,
        )

    # Retarget loop
    qpos_list = []
    i = 0
    fps_counter = 0
    fps_start = time.time()

    while True:
        if args.loop:
            i = (i + 1) % len(frames)
        else:
            i += 1
            if i >= len(frames):
                break

        # FPS display
        fps_counter += 1
        now = time.time()
        if now - fps_start >= 2.0:
            print(f"Retargeting FPS: {fps_counter / (now - fps_start):.1f}")
            fps_counter = 0
            fps_start = now

        # Retarget
        qpos = retargeter.retarget(frames[i])

        # Visualize
        if viewer is not None:
            viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=retargeter.scaled_human_data,
                rate_limit=args.rate_limit,
            )

        if args.save_path is not None:
            qpos_list.append(qpos)

    # Save
    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        motion_data = {
            "fps": fps,
            "root_pos": np.array([q[:3] for q in qpos_list]),
            "root_rot": np.array([q[3:7][[1, 2, 3, 0]] for q in qpos_list]),
            "dof_pos": np.array([q[7:] for q in qpos_list]),
            "local_body_pos": None,
            "link_body_list": None,
        }
        with open(args.save_path, "wb") as f:
            pickle.dump(motion_data, f)
        print(f"Saved to {args.save_path}")

    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
