"""Regression tests ensuring T22 external wrench and wrist lock stay disabled."""

from __future__ import annotations

import numpy as np


def test_t22_external_wrench_and_wrist_lock_disabled_by_default() -> None:
    from handson.sim.isaaclab import as019_screwdriver_handover_env as mod

    assert mod._AS019_EXTERNAL_WRENCH_ASSIST_ENABLED is False
    assert mod._AS019_SLIDER_WRIST_LOCK_ENABLED is False

    env = mod.AS019ScrewdriverHandoverEnv.__new__(mod.AS019ScrewdriverHandoverEnv)
    env._as019_slider_orientation_latched = True
    env._as019_slider_hand_orientation_locks = {
        "right": np.eye(3, dtype=np.float64),
        "left": np.eye(3, dtype=np.float64),
    }
    env._as019_last_metrics = {}
    assert env._slider_wrist_lock_active("right") is False
    assert env._slider_wrist_lock_active("left") is False

    class _FakeComposer:
        def __init__(self) -> None:
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1

    class _FakePeg:
        def __init__(self) -> None:
            self.permanent_wrench_composer = _FakeComposer()

        def set_external_force_and_torque(self, *args, **kwargs) -> None:
            raise AssertionError("External wrench assist must not fire when disabled")

    fake_peg = _FakePeg()
    env._scene = {"peg": fake_peg}
    env._torch = object()
    env._as019_failure_reason = ""
    env._as019_wrench_active = True
    env._as019_active_wrench_owners = ("right",)
    env._as019_slider_orientation_active_owners = ("right",)
    env._as019_slider_orientation_grace_owners = ()

    env._as019_pre_substep(0, 4)

    assert fake_peg.permanent_wrench_composer.resets == 1
    assert env._as019_wrench_active is False
    assert env._as019_active_wrench_owners == ()
    assert env._as019_slider_orientation_active_owners == ()
    assert env._as019_slider_orientation_grace_owners == ()
