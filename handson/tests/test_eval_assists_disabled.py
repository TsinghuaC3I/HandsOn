"""Regression tests ensuring collection-era assists remain disabled by default."""

from __future__ import annotations

import inspect


def test_t01_bc021_left_hand_lock_disabled_by_default() -> None:
    from handson.sim.isaaclab import b320_bc021_env

    assert b320_bc021_env._BC021_LEFT_HAND_LOCK_ENABLED is False


def test_t04_pitcher_and_photograph_release_assist_disabled_by_default(
    monkeypatch,
) -> None:
    from handson.sim.isaaclab import core_photograph_env, core_pitcher_env

    monkeypatch.delenv("HANDSON_B01_RELEASE_ASSIST", raising=False)
    assert core_pitcher_env.HandsOnABCIsaacLabEnv._b01_release_assist_enabled() is False
    assert core_photograph_env.HandsOnABCIsaacLabEnv._b01_release_assist_enabled() is False


def test_t10_carton_bilateral_guards_disabled_by_default() -> None:
    from handson.sim.isaaclab import b320_bimanual_env

    assert b320_bimanual_env._CARTON_BILATERAL_ASSIST_ENABLED is False


def test_t15_bc017_small_d6_fingertip_attachment_disabled_by_default() -> None:
    from handson.sim.isaaclab import b320_bc017_small_d6_env

    assert b320_bc017_small_d6_env._BC017_GRASP_ATTACHMENT_ENABLED is False
    env = b320_bc017_small_d6_env.HandsOnB320BC017IsaacLabEnv.__new__(
        b320_bc017_small_d6_env.HandsOnB320BC017IsaacLabEnv
    )
    env._launch_isaac = True
    env._bc017_grasp_attachment = {"left": None, "right": None}
    env._bc017_grasp_metrics = {"left": {}, "right": {}}
    env._set_bc017_grasp_joint_locked = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("6-DoF fingertip attachment must not lock when disabled")
    )
    env._update_bc017_grasp_attachment()
    for side in ("left", "right"):
        assert env._bc017_grasp_metrics[side]["active"] is False
        assert env._bc017_grasp_metrics[side]["reason"] == "disabled_for_physical_evaluation"


def test_comb02_fu015_preserves_subclass_owner_gate_hook() -> None:
    from handson.sim.isaaclab.fu015_collection_env import HandsOnFU015IsaacLabEnv

    src = inspect.getsource(HandsOnFU015IsaacLabEnv._after_task_physics_substep)
    assert "_hinge_assist_owner_ready(owner_ready, metrics)" in src
    assert "self._fu015_assist_active = False" in src
