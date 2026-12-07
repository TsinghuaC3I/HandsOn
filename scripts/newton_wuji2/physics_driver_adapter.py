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
        ISAACLAB_LOW_COST_DISPLAY ISAACSIM_DLSS_EXEC_MODE ISAACSIM_REALTIME_AA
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
    if live_cameras:
        os.environ["DEXJOCO_ISAACLAB_DEFER_CAMERA_RENDER"] = "0"
    intrinsics = source_root / "configs/cameras/realtek_0bda_5883_fleet_mean_848x480.yaml"
    if intrinsics.is_file():
        os.environ["DEXJOCO_FISHEYE_INTRINSICS_YAML"] = str(intrinsics)


def _episode_reset_kwargs(recording):
    kwargs = {"seed": int(recording["episode_reset_seed"])}
    if recording.get("target_label"):
        kwargs["target_label"] = recording["target_label"]
    return kwargs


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
        + "\n\n" + inspect.getsource(_episode_reset_kwargs),
        "_git_head": f'def _git_head() -> str:\n    return "{revision}"\n',
    }
    lines = source.splitlines(keepends=True)
    functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    # Work backwards so line numbers continue to refer to the original source.
    for name in sorted(replacements, key=lambda n: functions[n].lineno, reverse=True):
        node = functions[name]
        lines[node.lineno - 1:node.end_lineno] = [replacements[name]]
    adapted = "".join(lines)
    before = 'observation, _info = env.reset(seed=int(recording["episode_reset_seed"]))'
    if adapted.count(before) != 1:
        raise ValueError(f"Unrecognized episode reset in driver for {revision}")
    return adapted.replace(before, "observation, _info = env.reset(**_episode_reset_kwargs(recording))")
