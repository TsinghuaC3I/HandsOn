#!/usr/bin/env python3
"""Render Newton Wuji2 or W02 poses in the HandsOn room with calibrated three-view cameras."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "newton_sharpa_w02"))
from recording import digest
from trajectory import Trajectory
from scene import build
from official import Capture, task_name
from objects import Objects
from robot import Robot


def arguments(default_hand=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--runtime", type=Path, required=True, help="Extracted HandsOn V16 replay runtime")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--xml-dir", type=Path, help="W02 collection xmls directory")
    source.add_argument("--mesh-dir", type=Path, help="Verified output of prepare_visuals.py")
    p.add_argument("--robot-assets", type=Path, default=Path(__file__).resolve().parents[2]
                   / "handson/handson/assets/rendering/robot")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--isaac-lab", type=Path, default=os.environ.get("ISAAC_LAB_DIR"))
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--reference", action="store_true", help="Diagnostic W02 MJCF colours on the stock arm")
    p.add_argument("--frames", type=int, nargs="+", help="Diagnostic frames, zero-based")
    p.add_argument("--max-frames", type=int, default=0)
    p.set_defaults(hand=default_hand)
    a = p.parse_args()
    if a.max_frames < 0 or (a.max_frames and a.frames):
        p.error("Use a nonnegative frame limit or explicit frame indices")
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
    driver.FLAGS([sys.argv[0]])
    return driver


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


def write_camera_info(directory, contract):
    """Preserve the effective calibrated projection, including principal point and distortion."""
    info = {}
    for role, spec in contract["cameras"].items():
        record = dict(spec, video_file=f"{role}.mp4", camera_key=role)
        if role != "main":
            record["world_pose_source"] = f"RENDER.json frames[].wrist_to_world_opengl.{role}"
        info[role] = record
        (directory / f"{role}_camera_info.json").write_text(json.dumps(record, indent=2) + "\n")
    payload = {"schema": "handson.newton.camera_info.v1", "camera_info": info}
    (directory / "camera_info.json").write_text(json.dumps(payload, indent=2) + "\n")


def capture(a):
    from PIL import Image
    trace = Trajectory(a.episode, a.runtime)
    if getattr(a, "hand", None) and a.hand != trace.hand:
        raise ValueError(f"Expected {a.hand}, got {trace.hand}")
    if trace.hand == "sharpa" and not (a.xml_dir or a.mesh_dir):
        raise ValueError("Provide W02 visual sources using --mesh-dir or --xml-dir")
    meta, poses, states = trace.meta, trace.poses, trace.state
    frames = a.frames if a.frames is not None else range(min(a.max_frames or trace.count, trace.count))
    if a.frames is not None and (not frames or min(frames) < 0 or max(frames) >= len(states)
                                 or len(set(frames)) != len(frames)):
        raise ValueError("Invalid diagnostic frame list")
    a.output.mkdir(parents=True, exist_ok=False)
    driver = setup(a)
    task = task_name(meta["task_name"])
    recording = trace.recording
    raw, wrapped, config = build(task, recording["collection_run_seed"], recording["episode_reset_seed"],
                                 a.output, a.spp)
    receipt = raw.default_appearance_report
    (a.output / "APPEARANCE.json").write_text(json.dumps(receipt, indent=2, default=str))
    objects = Objects(raw, trace)
    robot = Robot(raw, a, trace)
    video_dir = a.output / "videos" if trace.hand == "wuji2" else a.output
    video_dir.mkdir(exist_ok=True)
    camera = Capture(raw)
    report = {"reference": a.reference, "episode": meta["episode_id"], "source_sha256": digest(a.episode / "replay.zarr.zip"),
              "task": meta["task_name"], "hand": trace.hand, "diagnostic": bool(a.frames or a.max_frames), "physical_replay": False,
              "source_frames": len(states), "camera_profile": camera.profile, "camera_contract": camera.contract,
              "frames": [], "spp": a.spp}
    writers = {}
    first_frames = {}
    for i in frames:
        objects.apply(i)
        robot.set_arms(i)
        next(iter(raw._robots.values()))._physics_sim_view.update_articulations_kinematic()
        raw._sim.forward()
        errors = robot.update(i)
        if not report["frames"]:
            # Keep the first pose still until the room textures and shaders resolve.
            for _ in range(3):
                camera(poses, i)
        rgb = camera(poses, i)
        dark_views = []
        occlusions = {}
        for key in driver.CANONICAL_CAMERA_KEYS:
            image = driver._safe_rgb(rgb[key])
            expected = tuple(camera.contract["cameras"][key]["image_hwc"])
            inside = objects.table_occlusion(camera.poses[key]) if key in camera.poses else None
            if inside:
                occlusions[key] = inside
            if (image.shape != expected or image.dtype != np.uint8
                    or (image.max() == image.min() and not (inside and image.max() == 0))):
                raise RuntimeError(f"Invalid frame {i} / {key}: {image.shape}, {image.dtype}, "
                                   f"range {image.min()}..{image.max()}, expected {expected}")
            if image.mean() < 2:
                dark_views.append(key)
            if a.frames is not None or i in (0, len(states) // 2, len(states) - 1):
                Image.fromarray(image).save(a.output / f"{key}_{i:06d}.png")
            if a.frames is None:
                if key not in writers:
                    first_frames[key] = image.copy()
                    writer = driver.Mp4VideoWriter.create_h264(
                        fps=30, codec="h264", input_pix_fmt="rgb24", crf=21,
                        thread_type="FRAME", thread_count=2)
                    writer.start(str(video_dir / f"{key}.partial.mp4"))
                    writers[key] = writer
                writers[key].write_frame(image)
        report["frames"].append({"index": i, "time_s": i / 30., "mount_errors": errors,
                                 "dark_views": dark_views, "table_occlusions": occlusions,
                                 "wrist_to_world_opengl": camera.poses})
        print("Rendered", i, flush=True)
    for writer in writers.values():
        writer.stop()
    report["handson"] = camera.verify(receipt)
    if not report["diagnostic"]:
        for key in writers:
            if all(key in row["dark_views"] for row in report["frames"]):
                raise RuntimeError(f"Entire stream is dark: {key}")
    if writers:
        for key, image in first_frames.items():
            check_video(video_dir / f"{key}.partial.mp4", len(frames), image.shape)
        write_camera_info(video_dir, camera.contract)
        for key in writers:
            (video_dir / f"{key}.partial.mp4").replace(video_dir / f"{key}.mp4")
    temporary = a.output / "RENDER.partial.json"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(a.output / "RENDER.json")


def main(default_hand=None):
    # Standalone Kit can hang during interpreter teardown, including on errors.
    # Only the successful path publishes a completion receipt.
    args = arguments(default_hand)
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


if __name__ == "__main__":
    main()
