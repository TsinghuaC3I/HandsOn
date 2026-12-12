#!/usr/bin/env python3
"""Render measured W02 poses in the HandsOn room with calibrated three-view cameras."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from recording import SIDES, digest, read_episode


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--runtime", type=Path, required=True, help="Extracted HandsOn V16 replay runtime")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--xml-dir", type=Path, help="W02 collection xmls directory")
    source.add_argument("--mesh-dir", type=Path, help="Verified output of prepare_visuals.py")
    p.add_argument("--robot-assets", type=Path, default=Path(__file__).resolve().parents[2]
                   / "handson/handson/assets/rendering/robot")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--isaac-lab", type=Path, default=os.environ.get("ISAAC_LAB_DIR"))
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--reference", action="store_true", help="Diagnostic W02 MJCF colours on the stock arm")
    p.add_argument("--frames", type=int, nargs="+", help="Diagnostic frames, zero-based")
    a = p.parse_args()
    if not 16 <= a.spp <= 1024:
        p.error("Expected 16..1024 samples per pixel")
    for key, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, key, v.resolve())
    if a.output == a.episode or a.episode in a.output.parents:
        p.error("Keep output outside the source episode")
    return a


def setup(a):
    runtime = a.runtime
    paths = [Path(__file__).resolve().parents[2] / "handson", runtime, runtime / "source", runtime / "source/dexjoco"]
    if a.isaac_lab:
        paths.append(a.isaac_lab / "source/isaaclab")
    sys.path[:0] = [str(p) for p in paths]
    os.environ.update(DEXJOCO_ISAACSIM_ULTRA_RENDERING="1", DEXJOCO_ISAACSIM_OPTIX_DENOISER="1",
                      DEXJOCO_ISAACSIM_PATH_TRACING_SPP=str(a.spp),
                      DEXJOCO_ISAACSIM_PATH_TRACING_TOTAL_SPP=str(a.spp),
                      DEXJOCO_ISAACSIM_ACCURATE_CAMERA_VISIBILITY="1",
                      DEXJOCO_ISAACLAB_CACHE=str(a.output / "cache"),
                      DEXJOCO_V16_RUNTIME=str(runtime / "v16"), DEXJOCO_VIDEO_ENCODER="cpu")
    os.environ.pop("DEXJOCO_WUJI2_VISUAL", None)
    from scripts import isaac_render_arm_replay as driver
    from scripts import replay_demos_zarr as replay

    driver.FLAGS([sys.argv[0]])
    driver._configure_canonical_camera_postrender(source_backend="isaacsim_newton")
    from handson.sim.isaaclab import calibrated_cameras
    calibrated_cameras.install()
    return driver, replay


def scene(a, meta, driver, replay):
    task = meta["task_name"]
    driver._restore_recorded_fu015_kitchen_preview(a.episode, task)
    randomize, seed, reset_seed = driver._recorded_replay_settings(a.episode)
    from official import install_scene, task_name
    name = task_name(task)
    if task not in driver.CONFIG_MAPPING:
        raise ValueError(f"The selected replay runtime does not include {task}")
    config = driver.CONFIG_MAPPING[task]()
    # The archive supplies the task and articulated AR5. Its Wuji1 placeholder
    # shares the W02 flange and palm frames. Retire its visuals before capture.
    env = config.get_environment(policy_mode=True, render_mode="rgb_array", randomize=randomize,
                                 randomize_dynamics=False, seed=seed, sim_backend="isaacsim",
                                 arm_type="rokae", hand_type="wuji1")
    env.reset(**({} if reset_seed is None else {"seed": reset_seed}))
    replay.reapply_reference_robot_appearance_for_replay(env)
    raw = env.unwrapped
    receipt = install_scene(raw, name, seed if reset_seed is None else reset_seed, a.spp)
    (a.output / "APPEARANCE.json").write_text(json.dumps(receipt, indent=2))
    return env, config, raw._stage, receipt


def restore_objects(raw, parts):
    if "fan_joint_positions" not in parts:
        raw.restore_recorded_initial_state(parts)
        return
    # Generic rigid pose setters cannot move individual articulated fan ribs.
    # Restore the native fan with its own centre xyzw pose and named hinge order.
    raw.restore_recorded_initial_state({"table_delta_height": parts["table_delta_height"]})
    view = raw._p001_articulation_view
    transform = view.get_root_transforms().clone()
    dofs = view.get_dof_positions().clone()
    ids = raw._torch.arange(view.count, dtype=raw._torch.long, device=transform.device)
    transform[0] = transform.new_tensor(parts["fan_center_pose"])
    dofs[0, list(raw._p001_active_dof_indices)] = dofs.new_tensor(parts["fan_joint_positions"])
    view.set_root_transforms(transform, ids)
    view.set_dof_positions(dofs, ids)
    next(iter(raw._robots.values()))._physics_sim_view.update_articulations_kinematic()
    if not np.allclose(raw._active_joint_state()[0], parts["fan_joint_positions"], atol=1e-5):
        raise RuntimeError("Fan joint readback mismatch")


def check_video(path, expected_frames, shape):
    """Decode the complete stream before publishing a successful receipt."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != 30 or (stream.height, stream.width, 3) != shape:
            raise RuntimeError(f"Unexpected camera format in {path}")
        count = sum(1 for _ in container.decode(video=0))
        if count != expected_frames:
            raise RuntimeError(f"Expected {expected_frames} frames in {path}, got {count}")


def capture(a):
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from appearance import install, apply_pose

    meta, states, arms, poses = read_episode(a.episode)
    frames = a.frames if a.frames is not None else range(len(states))
    if a.frames is not None and (not frames or min(frames) < 0 or max(frames) >= len(states)
                                 or len(set(frames)) != len(frames)):
        raise ValueError("Invalid diagnostic frame list")
    a.output.mkdir(parents=True, exist_ok=False)
    driver, replay = setup(a)
    env, config, stage, receipt = scene(a, meta, driver, replay)
    raw = env.unwrapped
    raw.image_obs = False  # Suppress discard-only intermediate observations while restoring state.
    layout = replay._initial_state_layout(raw, config)
    ops = install(stage, a)
    from official import Capture
    camera = Capture(raw)
    report = {"reference": a.reference, "episode": meta["episode_id"], "source_sha256": digest(a.episode / "replay.zarr.zip"),
              "task": meta["task_name"], "diagnostic": a.frames is not None, "physical_replay": False,
              "source_frames": len(states), "camera_profile": camera.profile, "camera_contract": camera.contract,
              "frames": [], "spp": a.spp}
    writers = {}
    first_frames = {}
    for i in frames:
        restore_objects(raw, replay._split_initial_state(config, states[i], layout))
        raw.apply_recorded_visual_arm_qpos(arms[i])
        apply_pose(ops, poses, i)
        errors = {}
        for side in SIDES:
            name = f"{side}_wrist_fisheye_mount"
            measured = poses[name][i]
            actual = raw._native_robot_body_pose_matrix(side, name)
            err = np.linalg.norm(actual[:3, 3] - measured[:3])
            angle = (Rotation.from_matrix(actual[:3, :3]).inv() * Rotation.from_quat(measured[3:])).magnitude()
            if err > 5e-5 or angle > 5e-4:
                raise RuntimeError(f"Misaligned {name} at {i}: {err} m, {angle} rad")
            errors[side] = {"translation_m": float(err), "angle_rad": float(angle)}
        if not report["frames"]:
            # Keep the first pose still until the room textures and shaders resolve.
            for _ in range(3):
                camera(poses, i)
        rgb = camera(poses, i)
        for key in driver.CANONICAL_CAMERA_KEYS:
            image = driver._safe_rgb(rgb[key])
            expected = tuple(camera.contract["cameras"][key]["image_hwc"])
            if image.shape != expected or image.mean() < 10 or image.std() < 2:
                raise RuntimeError(f"Invalid frame {i} / {key}")
            if a.frames is not None or i in (0, len(states) // 2, len(states) - 1):
                Image.fromarray(image).save(a.output / f"{key}_{i:06d}.png")
            if a.frames is None:
                if key not in writers:
                    first_frames[key] = image.copy()
                    writer = driver.Mp4VideoWriter.create_h264(
                        fps=30, codec="h264", input_pix_fmt="rgb24", crf=21,
                        thread_type="FRAME", thread_count=2)
                    writer.start(str(a.output / f"{key}.partial.mp4"))
                    writers[key] = writer
                writers[key].write_frame(image)
        report["frames"].append({"index": i, "time_s": i / 30., "mount_errors": errors})
        print("Rendered", i, flush=True)
    for writer in writers.values():
        writer.stop()
    report["handson"] = camera.verify(receipt)
    if writers:
        for key, image in first_frames.items():
            check_video(a.output / f"{key}.partial.mp4", len(states), image.shape)
        driver.write_video_camera_info(
            videos_dir=a.output, camera_keys=driver.CANONICAL_CAMERA_KEYS, first_frames=first_frames,
            intrinsics_yaml=driver.FLAGS.arm_replay_fisheye_intrinsics_yaml,
            camera_views={}, camera_profile=report["camera_profile"])
        for key in writers:
            (a.output / f"{key}.partial.mp4").replace(a.output / f"{key}.mp4")
    temporary = a.output / "RENDER.partial.json"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(a.output / "RENDER.json")


if __name__ == "__main__":
    # Standalone Kit can hang during interpreter teardown, including on errors.
    # Only the successful path publishes a completion receipt.
    args = arguments()
    try:
        capture(args)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
