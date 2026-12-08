"""Build an episode-aware driver from the collector's original physics replay script."""

import ast
import inspect
import os
import re
from pathlib import Path


def _apply_recorded_environment(manifest, *, source_root: Path, live_cameras: bool):
    """Restore simulator settings, using local paths for the installed programs and assets."""
    import re

    # These names are scalar controls used by the scene, controller or renderer.
    # Collector machines also record executables, status files and cloud settings.
    scalar_settings = """
        ARM_TYPE ENABLE_ISAACSIM_NEWTON GPU_MODE GPU_RENDERING HAND_TARGET_CONTROL
        HUMAN_CAMERA_DISTANCE HUMAN_VIEW_CAMERA HUMAN_VIEW_DISTANCE HUMAN_VIEW_LOCK
        HUMAN_VIEW_LOOKAT_X_OFFSET HUMAN_VIEW_LOOKAT_Z_OFFSET
        ISAACLAB_ARM_IK_BACKEND ISAACLAB_ARM_MAX_JOINT_STEP ISAACLAB_ARM_MAX_SITE_STEP
        ISAACLAB_ARM_TARGET_ALPHA ISAACLAB_ARM_TARGET_JUMP_DELTA ISAACLAB_ARM_TARGET_JUMP_LIMIT
        ISAACLAB_ARM_TARGET_POS_DEADBAND ISAACLAB_ARM_TARGET_ROT_DEADBAND_DEG
        ISAACLAB_ARM_TARGET_ROT_JUMP_DEG ISAACLAB_CONTROL_DT ISAACLAB_CONTROL_HZ
        ISAACLAB_DEFER_ARM_RENDER ISAACLAB_DEFER_CAMERA_RENDER ISAACLAB_DEVICE
        ISAACLAB_LIVE_MAIN_CAMERA_ONLY ISAACLAB_LOW_COST_DISPLAY ISAACSIM_DLSS_EXEC_MODE ISAACSIM_REALTIME_AA
        ISAACSIM_VIEWPORT_HEIGHT ISAACSIM_VIEWPORT_ONLY ISAACSIM_VIEWPORT_WIDTH
        NEWTON_ARM_MAX_JOINT_STEP NEWTON_SOLVER_PROFILE ROKAE_IK_BACKEND
        ROKAE_WUJI_ARM_ACTUATOR ROKAE_WUJI_HEAD_CAMERA_FOVY ROKAE_WUJI_TABLETOP_RESET
        SIM_BACKEND STABLE_RECORDING_ORIGIN WUJI_HAND_ACTUATOR
    """
    variables = manifest.get("environment", {}).get("variables", {})
    for suffix in scalar_settings.split():
        name = "DEXJOCO_" + suffix
        if name in variables:
            value = str(variables[name])
            if not re.fullmatch(r"[A-Za-z0-9_:+.\-]{1,64}", value):
                raise ValueError(f"Invalid scalar setting {name}")
            os.environ[name] = value
    os.environ["DEXJOCO_ROOT"] = str(source_root)
    os.environ["DEXJOCO_RECORD_NEWTON_GROUND_TRUTH"] = "1"
    os.environ["DEXJOCO_ISAACLAB_DIRECT_HAND_CONTROL"] = "0"
    if live_cameras or manifest.get("recording", {}).get("online_camera_capture_scope") == "all_canonical_live":
        os.environ["DEXJOCO_ISAACLAB_DEFER_CAMERA_RENDER"] = "0"
    intrinsics = source_root / "configs/cameras/realtek_0bda_5883_fleet_mean_848x480.yaml"
    if intrinsics.is_file():
        os.environ["DEXJOCO_FISHEYE_INTRINSICS_YAML"] = str(intrinsics)


def _episode_reset_kwargs(recording):
    kwargs = {"seed": int(recording["episode_reset_seed"])}
    if recording.get("target_label"):
        kwargs["target_label"] = recording["target_label"]
    return kwargs


def _apply_replay_profile(newton_schema):
    profile = newton_schema.get("determinism", {}).get("profile")
    if profile is not None:
        os.environ["DEXJOCO_NEWTON_REPLAY_PROFILE"] = str(profile)


def _configure_recorded_cameras(manifest, render_videos):
    """Restore the live camera setup used by the frozen P0-02 collector."""
    recording = manifest["recording"]
    if (manifest["task"]["name"] == "p0_02_hold_lever_open_latched_door"
            and recording.get("online_camera_capture_scope") == "all_canonical_live"):
        from dexjoco.sim.isaaclab import abc_collection_env

        scene = abc_collection_env.DexJoCoABCIsaacLabEnv
        setup = scene._setup_isaaclab
        set_hidden = scene._set_deferred_robot_body_hidden

        def setup_live(self):
            self.image_obs = True
            self._deferred_camera_render = False
            self._live_main_camera_only = False
            self._recording_head_camera_eye = (-1.21, -1.27, 1.71)
            self._recording_head_camera_quat_wxyz = tuple(abc_collection_env.camera_quat_wxyz_from_eye_target(
                self._recording_head_camera_eye, (-0.38, 0.07, 1.04)))
            return setup(self)

        def show_robot(self, hidden):
            return set_hidden(self, False)

        scene._setup_isaaclab = setup_live
        scene._set_deferred_robot_body_hidden = show_robot
    elif render_videos:
        _force_live_recording_cameras()


def _recorded_scene_options(manifest):
    recording = manifest["recording"]
    if manifest["task"]["name"] == "p0_02_hold_lever_open_latched_door" and recording.get("headless") is True:
        return {"headless": True, "hz": 0, "render_resolution": (720, 960)}
    return {}


def _as019_control_step(native_step, raw_env, trace, schema, drive, action, layout):
    """Keep the collector's contact-dependent grasp forces and exact robot commands."""
    import numpy as np

    if layout != "right_pose_hand_then_left_pose_hand":
        raise ValueError(f"Unknown AS019 action layout {layout!r}")
    action = np.asarray(action)
    width = 7 + raw_env._hand_action_dim
    if action.shape != (2 * width,) or not np.isfinite(action).all():
        raise ValueError("Invalid recorded AS019 hand commands")
    name = "_dexjoco_pre_physics_substep_callback"
    task_force = getattr(raw_env, name, None)
    if not callable(task_force) or task_force != raw_env._as019_pre_substep:
        raise RuntimeError("AS019 requires its original contact-driven pre-substep callback")
    # _apply_action updates the operator's commanded poses and hand closure.
    # The live force controller uses these commands to release/maintain grasp.
    # The robot drives are supplied from the recording without solving IK.
    raw_env._apply_action({"right": action[:width], "left": action[width:]})

    class TaskDriveTrace:
        substep = 0

        def apply_robot_joint_targets(self, targets, recorded_schema):
            task_force(self.substep, drive.substep_count)
            self.substep += 1
            return trace.apply_robot_joint_targets(targets, recorded_schema)

    # The collector's replay helper owns the pre-step slot while it validates
    # and applies each drive. Compose the known force hook at that boundary.
    setattr(raw_env, name, None)
    try:
        return native_step(raw_env, TaskDriveTrace(), schema, drive)
    finally:
        setattr(raw_env, name, task_force)


def _physics_snapshots(data, fields):
    """Read the recorded drives and every task-specific field marked for physical replay."""
    import numpy as np

    signals = {}
    for name in data.array_keys():
        field = name.removeprefix("next_")
        if fields.get(field, {}).get("physical_replay") is True or field.startswith(("newton_", "mobile_")):
            signals[name] = np.asarray(data[name][:])
        elif field.startswith(("dq_", "kitchen_")):
            signals[name] = data[name]

    def snapshot(index, *, after):
        return {name.removeprefix("next_"): values[index] for name, values in signals.items()
                if name.startswith("next_") == after}

    return snapshot


def rigid_state_errors(actual, expected):
    """Compare xyz, wxyz and velocities, allowing matched zero-quaternion padding."""
    import numpy as np

    a = np.asarray(actual, np.float64).reshape(-1, 13)
    e = np.asarray(expected, np.float64).reshape(-1, 13)
    if a.shape != e.shape or not np.isfinite(a).all() or not np.isfinite(e).all():
        raise ValueError("Rigid state readback and recording must have matching shapes and finite values")
    qa, qe = a[:, 3:7], e[:, 3:7]
    na, ne = np.linalg.norm(qa, axis=1), np.linalg.norm(qe, axis=1)
    valid = na > 1e-12
    if not np.isfinite(na).all() or not np.isfinite(ne).all() or not np.array_equal(valid, ne > 1e-12):
        raise ValueError("Invalid quaternion in rigid state readback or recording")
    angle = 0.0
    if np.any(valid):
        dot = np.sum((qa[valid] / na[valid, None]) * (qe[valid] / ne[valid, None]), axis=1)
        angle = float(np.max(2.0 * np.arccos(np.clip(np.abs(dot), 0.0, 1.0))))

    def maximum_distance(start, end):
        distance = np.linalg.norm(a[:, start:end] - e[:, start:end], axis=1)
        return float(np.max(distance, initial=0.0))

    return {
        "position_m": maximum_distance(0, 3),
        "quaternion_angle_rad": angle,
        "linear_velocity_m_s": maximum_distance(7, 10),
        "angular_velocity_rad_s": maximum_distance(10, 13),
    }


def adapt_driver(source: str, revision: str) -> str:
    """Apply the release-specific changes to a pinned, unmodified collector driver."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("A full collector git revision is required")
    replacements = {
        "rigid_state_errors": inspect.getsource(rigid_state_errors),
        "_apply_recorded_environment": inspect.getsource(_apply_recorded_environment)
        + "\n\n" + inspect.getsource(_episode_reset_kwargs) + "\n\n" + inspect.getsource(_apply_replay_profile)
        + "\n\n" + inspect.getsource(_configure_recorded_cameras)
        + "\n\n" + inspect.getsource(_recorded_scene_options) + "\n\n" + inspect.getsource(_as019_control_step)
        + "\n\n" + inspect.getsource(_physics_snapshots),
        "_git_head": f'def _git_head() -> str:\n    return "{revision}"\n',
    }
    lines = source.splitlines(keepends=True)
    functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    # Work backwards so line numbers continue to refer to the original source.
    for name in sorted(replacements, key=lambda n: functions[n].lineno, reverse=True):
        node = functions[name]
        lines[node.lineno - 1:node.end_lineno] = [replacements[name]]
    adapted = "".join(lines)
    required_profile = ('    os.environ["DEXJOCO_NEWTON_REPLAY_PROFILE"] = str(\n'
                        '        newton_schema["determinism"]["profile"]\n    )')
    if adapted.count(required_profile) != 1:
        raise ValueError(f"Unrecognized determinism settings in driver for {revision}")
    adapted = adapted.replace(required_profile, "    _apply_replay_profile(newton_schema)")
    adapted = adapted.replace("sorted(comparator.first_violation.items(), key=lambda kv: kv[1])[:12]",
                              "sorted(comparator.first_violation.items(), key=lambda kv: kv[1])")
    before = 'observation, _info = env.reset(seed=int(recording["episode_reset_seed"]))'
    if adapted.count(before) != 1:
        raise ValueError(f"Unrecognized episode reset in driver for {revision}")
    adapted = adapted.replace(before, "observation, _info = env.reset(**_episode_reset_kwargs(recording))")
    # The historical loop loads only hard-coded prefixes and assumes all
    # objects have free rigid bodies. Some tasks record articulated roots
    # and name their task-specific contact and evaluator traces separately.
    start = adapted.index("    source = {")
    stop = adapted.index("    source_succeed = ", start)
    adapted = adapted[:start] + '    snapshot = _physics_snapshots(data, environment_schema["fields"])\n' + adapted[stop:]
    start = adapted.index("    def snapshot(index:", start)
    stop = adapted.index("    comparator = TraceComparator(", start)
    adapted = adapted[:start] + adapted[stop:]
    if adapted.count('["newton_task_rigid_body_state"]') != 4:
        raise ValueError(f"Unrecognized body-state comparison in {revision}")
    adapted = adapted.replace('["newton_task_rigid_body_state"]', "[task_body_field]")
    marker = "    comparator = TraceComparator("
    adapted = adapted.replace(marker, '    task_body_field = ("newton_task_rigid_body_state"\n'
                              '                       if "newton_task_rigid_body_state" in environment_schema["fields"]\n'
                              '                       else "newton_task_articulation_root_state")\n' + marker)
    adapted = adapted.replace('        "task": task_name,', '        "task": task_name,\n'
                              '        "task_body_position_field": task_body_field,')
    step = "            after = snapshot(index, after=True)"
    cameras = "    if args.render_dir is not None:\n        _force_live_recording_cameras()"
    constructor = "            render_mode=render_mode,"
    if any(adapted.count(anchor) != 1 for anchor in (step, cameras, constructor)):
        raise ValueError(f"Unrecognized collector replay loop or camera setup in {revision}")
    # BC012's collection-time hand hook updates its contact/grasp/release
    # counters from the live scene before each control frame. Stepping drive
    # targets directly bypasses this evaluator hook.
    adapted = adapted.replace(step, '            if task_name == "bench320_bc012_dual_can_synchronized_bin_load":\n'
                              '                raw_env._postprocess_hand_action()\n' + step)
    invoke = ('run_newton_drive_control_step(\n'
              '                    raw_env, trace, schema, drive_path.control_step(after)\n                )')
    if adapted.count(invoke) != 1:
        raise ValueError(f"Unrecognized recorded drive invocation in {revision}")
    adapted = adapted.replace(invoke, '_as019_control_step(\n'
                              '                    run_newton_drive_control_step, raw_env, trace, schema,\n'
                              '                    drive_path.control_step(after), data["action"][index],\n'
                              '                    recording["action_storage_layout"],\n'
                              '                ) if task_name == "b320_as019_screwdriver_safe_orientation_handover"\n'
                              '                else ' + invoke)
    adapted = adapted.replace(cameras, "    _configure_recorded_cameras(manifest, args.render_dir is not None)")
    return adapted.replace(constructor, constructor + "\n            **_recorded_scene_options(manifest),")


def run_with_recorded_table(receipt_path, driver, driver_args):
    """Run the collector with its recorded 48-entry texture pool and audit the seeded draw."""
    import json
    import runpy
    import sys

    sys.path[0] = str(driver.parent)
    from dexjoco.sim import table_materials

    episode = Path(driver_args[0])
    appearance = table_materials.recorded_table_appearance(episode)
    chosen = {}

    class CatalogTexture(type(Path())):
        """Path to the captured color map, retaining the collector's original catalog entry."""

    # The collector reuses the one archived material at every index, preserving
    # its RNG draw. Keep the catalog identity as well so we can check the
    # material it actually selects on the final episode reset.
    with table_materials.table_render_context(episode, "recorded"):
        textures = tuple(CatalogTexture(path.with_name(re.sub(r"^[0-9a-f]{12}_", "", path.name)))
                         for path in table_materials.available_table_textures())
        for texture, item in zip(textures, table_materials.material_catalog(), strict=True):
            texture.catalog_name = Path(item["maps"]["color"]).name
        author = table_materials.author_table_material

        def record_material(stage, path, *, texture, **kwargs):
            result = author(stage, path, texture=texture, **kwargs)
            if path in appearance["bindings"]:
                chosen[path] = getattr(texture, "catalog_name", None)
                receipt_path.write_text(json.dumps(chosen), encoding="utf-8")
            return result

        table_materials.available_table_textures = lambda: textures
        table_materials.author_table_material = record_material
        sys.argv = [str(driver), *driver_args]
        runpy.run_path(str(driver), run_name="__main__")


if __name__ == "__main__":
    import sys

    run_with_recorded_table(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
