"""Regression tests for T22 (AS019) exact 5-collider convex hull scoring v3."""

from __future__ import annotations

import math

import numpy as np
import pytest


def _quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return unit quaternion (w, x, y, z) for intrinsic ZYX (R = Rz @ Ry @ Rx)."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    q = np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return q / np.linalg.norm(q)


def _make_stub_env(mod, *, scoring_version: int = 3, delta_h: float = 0.0):
    env = mod.AS019ScrewdriverHandoverEnv.__new__(mod.AS019ScrewdriverHandoverEnv)
    env._as019_scoring_version = mod.validate_as019_scoring_version(scoring_version)
    env.delta_h = np.asarray([delta_h], dtype=np.float64)
    env._socket_ori_pose = np.asarray(
        [-0.20, 0.15, 0.90 + delta_h + mod._MARKER_CENTER_ABOVE_TABLE_M, 1.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )
    env._as019_table_safety_available = False
    env._as019_table_safety_views = {}
    env._as019_table_safety_filter_paths = {}
    env._as019_contact_views = {}
    env._as019_contact_filter_paths = {}
    env._as019_owner_contact_records = {}
    env._as019_contact_available = False
    env._as019_contact_query_valid = True
    env._as019_contact_query_error = ""
    env._as019_assist_anchor = {}
    env._as019_stage = 2
    env._as019_stage_name = "await_zone_landing"
    env._as019_event_steps = np.asarray([1, 2, -1, -1, -1], dtype=np.int64)
    env._as019_receiver_hold_counter = 0
    env._as019_right_release_counter = 0
    env._as019_receiver_hold_complete_step = -1
    env._as019_failure_reason = ""
    env._as019_progress_reset_candidate_counter = 0
    env._as019_metrics_generation = 0
    env._right_hand = np.zeros(16, dtype=np.float64)
    env._left_hand = np.zeros(16, dtype=np.float64)
    env._right_tcp_pose = np.asarray([0.0, 0.0, 1.1, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    env._left_tcp_pose = np.asarray([0.0, 0.0, 1.1, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    empty_role = {
        "touch": False,
        "pinch": False,
        "total_force": 0.0,
        "thumb_force": 0.0,
        "opposing_force": 0.0,
        "contact_local_x": None,
        "maximum_separation": float("inf"),
        "minimum_separation": float("inf"),
        "radial_cosine": 0.0,
        "radial_span_m": 0.0,
        "penetration_violation": False,
    }
    empty_tip = {
        "contact": False,
        "force": 0.0,
        "contact_local_x": None,
        "minimum_separation": float("inf"),
        "penetration_violation": False,
    }
    env._sample_owner_contact_records = lambda: {
        "right_fingers": [],
        "left_fingers": [],
        "left_palm": [],
    }
    env._right_tail_contact_evidence = lambda: dict(empty_role)
    env._left_middle_contact_evidence = lambda: dict(empty_role)
    env._left_tip_palm_contact_evidence = lambda: dict(empty_tip)
    env._tool_velocity = lambda: np.zeros(6, dtype=np.float64)
    env._palm_local_x = lambda _side: 0.0
    env._outward_alignment = lambda: 1.0
    env._tip_to_left_palm_distance = lambda: 0.25
    return env


def test_validate_as019_scoring_version() -> None:
    from handson.sim.isaaclab import as019_screwdriver_handover_env as mod

    assert mod.validate_as019_scoring_version(1) == 1
    assert mod.validate_as019_scoring_version(2) == 2
    assert mod.validate_as019_scoring_version(3) == 3
    for bad in (0, 4, -1, True, False, "3", 3.0, None):
        with pytest.raises(ValueError):
            mod.validate_as019_scoring_version(bad)


def test_tool_hull_vertices_and_support_depth() -> None:
    from handson.sim.isaaclab import as019_screwdriver_handover_env as mod

    assert mod._TOOL_HULL_VERTICES.shape == (254, 3)
    assert mod._TOOL_HULL_VERTICES.flags.writeable is False

    # Under natural ~4.45 deg pitch + 45 deg roll, the legacy 5-AABB proxy
    # overestimates downward support depth by > 5 mm (creating fake penetration),
    # while the exact 5-collider convex hull stays physically tight.
    q_pitched_rolled = _quat_from_euler_xyz(
        math.radians(45.0), math.radians(4.45), 0.0
    )
    box_depth = mod._tool_vertical_support_depth(q_pitched_rolled)
    hull_depth = mod._tool_hull_vertical_support_depth(q_pitched_rolled)
    assert hull_depth < box_depth
    assert (box_depth - hull_depth) > 0.005

    # Across arbitrary orientations, exact hull depth never exceeds AABB-union depth.
    for roll_deg in (-90.0, -45.0, -22.5, 0.0, 22.5, 45.0, 90.0, 180.0):
        for pitch_deg in (-10.0, 0.0, 4.45, 10.0):
            q = _quat_from_euler_xyz(
                math.radians(roll_deg), math.radians(pitch_deg), 0.3
            )
            assert (
                mod._tool_hull_vertical_support_depth(q)
                <= mod._tool_vertical_support_depth(q) + 1e-6
            )


def test_table_safety_metrics_uses_hull_gap_in_v3_and_box_gap_in_legacy() -> None:
    from handson.sim.isaaclab import as019_screwdriver_handover_env as mod

    q = _quat_from_euler_xyz(math.radians(45.0), math.radians(4.45), 0.0)
    hull_depth = mod._tool_hull_vertical_support_depth(q)
    table_top = 0.90
    # Rest the screwdriver's exact convex hull flush on the tabletop.
    tool_pose = np.asarray([-0.20, 0.15, table_top + hull_depth, *q], dtype=np.float64)

    env_v3 = _make_stub_env(mod, scoring_version=3)
    env_v3._peg_ori_pose = tool_pose.copy()
    m_v3 = env_v3._table_safety_metrics()
    assert abs(m_v3["tool_table_analytic_gap_m"]) < 1e-9

    env_v2 = _make_stub_env(mod, scoring_version=2)
    env_v2._peg_ori_pose = tool_pose.copy()
    m_v2 = env_v2._table_safety_metrics()
    assert m_v2["tool_table_analytic_gap_m"] < -0.005


def test_zone_inside_v3_fixes_rolled_center_z_and_yaw_containment() -> None:
    from handson.sim.isaaclab import as019_screwdriver_handover_env as mod

    table_top = 0.90

    # Case 1: Flat placement rolled -90 deg so the USD root (+Y=43.75 mm off axis)
    # rises above 0.965 m while the screwdriver geometric center lies flat at ~0.926 m.
    q_roll_m90 = _quat_from_euler_xyz(math.radians(-90.0), 0.0, 0.0)
    rot_m90 = mod._quat_wxyz_to_matrix(q_roll_m90)
    hull_depth_m90 = mod._tool_hull_vertical_support_depth(q_roll_m90)
    root_z = table_top + hull_depth_m90
    assert root_z > 0.965
    center_offset_xy = rot_m90[:2, :] @ mod._TOOL_LOCAL_BOUNDS_CENTER
    pose_roll_m90 = np.asarray(
        [-0.20 - center_offset_xy[0], 0.15 - center_offset_xy[1], root_z, *q_roll_m90],
        dtype=np.float64,
    )

    env_v3 = _make_stub_env(mod, scoring_version=3)
    env_v3._peg_ori_pose = pose_roll_m90.copy()
    assert env_v3._metrics()["zone_inside"] is True

    env_v1 = _make_stub_env(mod, scoring_version=1)
    env_v1._peg_ori_pose = pose_roll_m90.copy()
    assert env_v1._metrics()["zone_inside"] is False

    # Case 2: Rotated 16 deg yaw inside the green marker zone.
    # The tapered shaft/blade easily fits in marker XY, whereas the legacy single
    # handle-width prism overflows marker Y.
    q_yaw16 = _quat_from_euler_xyz(0.0, 0.0, math.radians(16.0))
    rot_yaw16 = mod._quat_wxyz_to_matrix(q_yaw16)
    hull_depth_y16 = mod._tool_hull_vertical_support_depth(q_yaw16)
    # Center the hull midpoint on the marker center.
    hull_xy = mod._TOOL_HULL_VERTICES @ rot_yaw16[:2, :].T
    hull_mid = 0.5 * (hull_xy.min(axis=0) + hull_xy.max(axis=0))
    pose_yaw16 = np.asarray(
        [-0.20 - hull_mid[0], 0.15 - hull_mid[1], table_top + hull_depth_y16, *q_yaw16],
        dtype=np.float64,
    )

    env_v3._peg_ori_pose = pose_yaw16.copy()
    assert env_v3._metrics()["zone_inside"] is True

    env_v2 = _make_stub_env(mod, scoring_version=2)
    env_v2._peg_ori_pose = pose_yaw16.copy()
    assert env_v2._metrics()["zone_inside"] is False

    # Case 3: Out-of-zone XY shift and lifted Z are strictly rejected in v3.
    pose_out_xy = pose_yaw16.copy()
    pose_out_xy[1] += 0.12
    env_v3._peg_ori_pose = pose_out_xy
    assert env_v3._metrics()["zone_inside"] is False

    pose_high_z = pose_yaw16.copy()
    pose_high_z[2] += 0.15
    env_v3._peg_ori_pose = pose_high_z
    assert env_v3._metrics()["zone_inside"] is False

    # Case 4: Randomized table delta_h shifts the v3 landing ceiling consistently.
    env_v3_dh = _make_stub_env(mod, scoring_version=3, delta_h=0.05)
    pose_dh = pose_roll_m90.copy()
    pose_dh[2] += 0.05
    env_v3_dh._peg_ori_pose = pose_dh
    assert env_v3_dh._metrics()["zone_inside"] is True
