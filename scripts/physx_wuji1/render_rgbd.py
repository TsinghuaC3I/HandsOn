"""Reconstruct recorded pre-action frames in a fresh HandsOn PhysX process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image

from states import read_episode, read_render_inputs


def build(source, variant, out):
    from handson.evaluation import cameras, native, task_contracts
    from handson.sim.isaaclab import calibrated_cameras
    from handson.tasks.registry import TASKS
    from handson.replay.runtime import restore_episode_appearance

    task = source["public_task"]
    task_contracts.configure(task, variant)
    if task == "t15_open_drawers":
        # Three different drawer assemblies share this task ID. A two-DOF
        # recording alone does not determine the cabinet dimensions.
        from handson.evaluation import settings
        from handson.replay.provenance import describe
        from handson.sim.isaaclab import b_eval_setting
        index = source["episode_index"]
        origin = describe(f"e{index:06d}")
        profile, = [item for item in settings.task_spec(task)["profiles"]
                    if item["source_commit"] == origin["source"]["commit"]]
        selected = settings.select_setting(source["construction_seed"], task, index,
                                            forced_setting=profile["setting_id"])
        selection = out / "SETTING_SELECTION.json"
        selection.write_text(json.dumps(selected, indent=2))
        os.environ["HANDSON_B_EVAL_SELECTION"] = str(selection)
        b_eval_setting.selected.cache_clear()
    os.environ.update(
        HANDSON_ISAACLAB_CACHE=str(out / "scene-cache"),
        HANDSON_BACKGROUND_MODE="off",
        HANDSON_ISAACLAB_DEFER_CAMERA_RENDER="0",
        HANDSON_ISAACLAB_REQUIRE_REAL_RECORDING_CAMERAS="1",
        HANDSON_STABLE_RECORDING_ORIGIN="0",
        HANDSON_ISAACSIM_ULTRA_RENDERING="1",
        HANDSON_ISAACSIM_OPTIX_DENOISER="1",
        HANDSON_ISAACSIM_PATH_TRACING_SPP="32",
        HANDSON_ISAACSIM_PATH_TRACING_TOTAL_SPP="32",
        HANDSON_ISAACSIM_ACCURATE_CAMERA_VISIBILITY="1",
    )
    cameras.install_launcher()
    calibrated_cameras.install()
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    cameras.install_native_camera_creation(HandsOnABCIsaacLabEnv)
    adapter = TASKS[task].evaluation_adapter(variant)
    adapter.prepare_cameras()
    task_contracts.install_native_trace(task, out, variant)
    adapter.prepare(out)
    env, wrapped, _ = native.construct(task, source["construction_seed"], paper_variant=variant)
    if not env._cameras:
        env._init_recording_cameras()
    env.reset(seed=source["episode_reset_seed"])
    env.image_obs = False
    if task == "t17_open_latched_door":
        # The native door has no visible tabletop. Keep the same exception
        # as default_appearance without changing the pinned expert runtime.
        from handson.sim.isaaclab import default_appearance, room_appearance
        from handson.sim.isaaclab.render_assets import validate_assets
        materials = validate_assets() / "materials"
        if hashlib.sha256((materials / "ASSETS.json").read_bytes()).hexdigest() != source["appearance_assets_manifest_sha256"]:
            raise ValueError("Historical material bundle differs")
        env.default_appearance_report["room"] = room_appearance.apply(
            env._stage, env._cameras, source["appearance"], materials, table_required=False)
        default_appearance.verify_environment(env)
    else:
        restore_episode_appearance(env, dict(profile=source["appearance"],
            assets_manifest_sha256=source["appearance_assets_manifest_sha256"],
            source_metadata_sha256=source["render_metadata_sha256"]))
    from handson.sim.isaaclab.physx_ground_truth import PhysxGroundTruthTrace
    trace = PhysxGroundTruthTrace(env)
    return env, wrapped, trace


class Capture:
    def __init__(self, env, source):
        import omni.replicator.core as rep
        from handson.evaluation import cameras, camera_contracts
        from handson.sim.isaaclab import calibrated_cameras, recording_cameras
        self.env = env
        self.contract = camera_contracts.current()
        self.products = cameras.role_render_products(env._cameras)
        self.mask = recording_cameras.wrist_obstruction_visibility_records(env._stage)
        cameras.prepare_toggle_safe_annotators(env._cameras, self.products)
        cameras.canonicalize_stage_lights(env, self.products)
        calibrated_cameras.verify(env._cameras)
        self.depth = {}
        self.mounts = {}
        for role, sensor in cameras.SENSORS.items():
            spec = self.contract["cameras"][role]
            draw = source["cameras"][role]
            if not np.allclose(draw["intrinsic_matrix"][0], spec["K_effective"], atol=1e-3, rtol=0):
                raise ValueError(f"Historical intrinsics differ for {role}")
            nominal = spec["nominal_world_pose_opengl" if role == "main" else "nominal_camera_to_palm_opengl"]
            self.mounts[role] = np.asarray(nominal) @ cameras.pose_matrix(
                draw["translation_m"], draw["quaternion_wxyz"])
            texture = self.products[role]
            path, = cameras.render_product_paths(env._cameras[sensor])
            annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cpu")
            enabled = texture.get_updates_enabled()
            try:
                texture.set_updates_enabled(False)
                annotator.attach(path)
            finally:
                texture.set_updates_enabled(enabled)
            self.depth[role] = annotator

    def __call__(self, palms):
        import carb.settings
        from handson.evaluation import cameras
        from handson.sim.isaaclab import recording_cameras
        from handson.sim.isaaclab.compat import quat_wxyz_to_isaaclab, quat_isaaclab_to_wxyz
        from handson.sim.isaaclab.wrist_cable_visuals import update_wrist_cables

        env = self.env
        update_wrist_cables(env)
        poses, depths = {}, {}
        for role, name in cameras.SENSORS.items():
            camera = env._cameras[name]
            target = self.mounts[role]
            if role != "main":
                p = palms[role.removeprefix("wrist_")]
                target = cameras.pose_matrix(p[:3], p[3:7]) @ target
            q = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
            kw = dict(device=camera.device, dtype=env._torch.float32)
            camera._handson_sampled_pose = True
            try:
                camera.set_world_poses(env._torch.tensor(target[None, :3, 3], **kw),
                    env._torch.tensor(np.asarray(quat_wxyz_to_isaaclab(q))[None], **kw), convention="opengl")
            finally:
                camera._handson_sampled_pose = False
            poses[role] = target

        def mask(side):
            # The archived Wuji1 videos used the shared wrist visibility mask.
            recording_cameras.set_wrist_obstructions_hidden(env._stage, self.mask, bool(side))

        def one(role):
            camera = env._cameras[cameras.SENSORS[role]]
            for other, product in self.products.items():
                product.set_updates_enabled(other == role)
            for _ in range(6):
                env._sim.render()
                ready = cameras.has_frame(camera)
                if ready:
                    camera.update(0., force_recompute=True)
            if not ready:
                raise RuntimeError(f"Missing RGB buffer for {role}")
            rgb = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3]
            z = np.asarray(self.depth[role].get_data()).squeeze().copy()
            if (list(rgb.shape) != self.contract["cameras"][role]["image_hwc"]
                    or rgb.dtype != np.uint8 or rgb.max() == rgb.min()
                    or z.shape != rgb.shape[:2] or z.dtype != np.float32):
                raise RuntimeError(f"Invalid {role} buffers, RGB {rgb.shape}, depth {z.shape} {z.dtype}")
            z[~np.isfinite(z) | (z <= 0)] = np.nan
            if not np.isfinite(z).any():
                raise RuntimeError(f"Empty depth buffer for {role}")
            depths[role] = z
            xyz, quat = camera._view.get_world_poses()
            actual = cameras.pose_matrix(xyz[0].cpu().numpy(), quat_isaaclab_to_wxyz(quat[0].cpu().numpy()))
            if not np.allclose(actual, poses[role], rtol=0, atol=2e-5):
                raise RuntimeError(f"Camera pose readback failed for {role}")
            return rgb

        try:
            images, _ = cameras.capture_split_views(one, mask, carb.settings.get_settings(),
                                                     self.contract["photometry"])
        finally:
            for product in self.products.values():
                product.set_updates_enabled(True)
        return images, depths, poses


def validate_pose(trace, meta, frame):
    """Check the transforms that drive rendered geometry in source-name order."""
    actual = {**trace._sample_robot_fields(), **trace._sample_rigid_body_fields(),
              **trace._sample_articulation_fields()}
    errors = {}
    for key, entities, names in [
        ("physx_task_rigid_body_state", trace.rigid_bodies, "rigid_body_names"),
        ("physx_task_articulation_root_state", trace.articulations, "articulation_names"),
    ]:
        if key not in frame:
            continue
        if (names == "rigid_body_names" and not entities
                and meta["source_task"] == "b320_dual_drawer_synchronized_open"
                and meta[names] == ["fixture_base"] and len(trace.articulations) == 1):
            # The old two-drawer recorder also exported the fixed articulation
            # base as a rigid body. Check it against the one live base.
            base = actual["physx_task_articulation_root_state"][0, :7]
            errors[key] = float(np.max(np.abs(base - frame[key][0, :7])))
            continue
        target = [meta[names].index(entry.name) for entry in entities]
        if sorted(target) != list(range(len(meta[names]))):
            raise ValueError(f"Scene differs from recording for {names}")
        expected = frame[key][target, :7]
        measured = actual[key][:, :7].copy()
        measured[(expected[:, 3:] * measured[:, 3:]).sum(1) < 0, 3:] *= -1
        errors[key] = float(np.max(np.abs(measured - expected)))
    for k, entry in enumerate(trace.articulations):
        idx = meta["articulation_names"].index(entry.name)
        names = meta["articulation_dof_names"][entry.name]
        cols = [names.index(n) for n in entry.dof_names]
        key = "physx_task_articulation_dof_position"
        if len(names) != len(cols) or not frame["physx_task_articulation_dof_valid"][idx, cols].all():
            raise ValueError(f"Missing articulation coordinates for {entry.name}")
        if cols:
            errors[entry.name] = float(np.max(np.abs(actual[key][k, :len(cols)] - frame[key][idx, cols])))
    for k, robot in enumerate(trace.robots):
        row = meta["robot_sides"].index(robot.side)
        cols = [meta["robot_joint_names"][robot.side].index(n) for n in robot.joint_names]
        key = "physx_robot_joint_position"
        errors[robot.side] = float(np.max(np.abs(actual[key][k, :len(cols)] - frame[key][row, cols])))
        errors[robot.side + "_tcp_xyz"] = float(np.max(np.abs(
            actual["physx_tcp_state"][k, :3] - frame["physx_tcp_state"][row, :3])))
        for key in ("physx_robot_root_state", "physx_tcp_state"):
            recorded, measured = frame[key][row, :7], actual[key][k, :7].copy()
            if recorded[3:] @ measured[3:] < 0:
                measured[3:] *= -1
            errors[robot.side + "_" + key] = float(np.max(np.abs(recorded - measured)))
    if not all(np.isfinite(e) and e < 1e-5 for e in errors.values()):
        raise RuntimeError(f"Recorded pose readback failed {errors}")
    return errors


def run(args):
    meta, states = read_episode(args.root, args.episode)
    source = read_render_inputs(args.root, meta)
    task = source["public_task"]
    if not task:
        raise ValueError("Historical task without a Core scene. Use states.py to read its arrays.")
    frames = args.frames if args.frames is not None else range(meta["frames"])
    if len(frames) != len(set(frames)) or min(frames) < 0 or max(frames) >= meta["frames"]:
        raise ValueError("Expected unique zero-based public frame indices")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    from handson.evaluation import camera_contracts
    variant = "stabilize_body" if args.episode == "e013673" else None
    with camera_contracts.use(task, variant):
        env, wrapped, trace = build(source, variant, out)
        camera = Capture(env, source)
        rows = []
        for index in frames:
            f = {k: v[index] for k, v in states.items() if k.startswith("physx_")}
            for key in ("physx_robot_joint_valid", "physx_robot_root_valid", "physx_tcp_valid",
                        "physx_task_rigid_body_valid", "physx_task_articulation_root_valid"):
                if key in f and not f[key].all():
                    raise ValueError(f"Invalid {key} at {index}")
            trace.restore(f, {"physx": meta}, sync=True)
            errors = validate_pose(trace, meta, f)
            palms = dict(zip(meta["robot_sides"], f["physx_tcp_state"]))
            if not rows:
                for _ in range(3):
                    camera(palms)
            images, depth, poses = camera(palms)
            validate_pose(trace, meta, f)
            row = dict(frame_index=index, timestamp=index / meta["fps"], readback=errors, views={})
            for role in images:
                view = "front" if role == "main" else role
                folder = out / view
                folder.mkdir(exist_ok=True)
                Image.fromarray(images[role]).save(folder / f"{index:06d}.png")
                np.save(folder / f"{index:06d}.npy", depth[role], allow_pickle=False)
                row["views"][view] = dict(camera_to_world_opengl=poses[role].tolist(),
                    valid_fraction=float(np.isfinite(depth[role]).mean()))
            rows.append(row)
            print("FRAME", index, errors, flush=True)
        report = dict(episode=args.episode, source_archive_sha256=meta["archive_sha256"],
                      task=task, physical_replay=False, depth="optical axis, metres, NaN for no return",
                      camera_contract=camera.contract, frames=rows)
        (out / "RENDER.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+")
    args = parser.parse_args()
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    # This worker owns Kit. All result files have been closed above.
    sys.stdout.flush()
    os._exit(0)
