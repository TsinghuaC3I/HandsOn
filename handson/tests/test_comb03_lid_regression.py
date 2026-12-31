"""Comb03 #40. Synthetic checker tests plus an opt-in PhysX contact check.

The synthetic cases supply poses, velocities and force matrices. They exercise
the production view registration and success logic without a policy rollout.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from handson.sim.isaaclab.d_collection_env import HandsOnDIsaacLabEnv
from handson.tasks.eval_comb03_pass_block_and_close_box import contract as c


VIEWS = {(hand, body) for hand in ("left", "right") for body in (c.BLOCK, c.LID)}


@pytest.mark.skipif(os.getenv("HANDSON_TEST_COMB03_PHYSX") != "1",
                    reason="Requires a dedicated Isaac Sim GPU process")
def test_physx_reset_and_lid_contact_with_each_hand(tmp_path):
    """Run Kit in a child so fast application shutdown cannot mask assertions."""
    receipt = tmp_path / "views.json"
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(receipt)],
        check=True,
        timeout=600,
    )
    result = json.loads(receipt.read_text())
    available = {(side, body): ok for side, body, ok in result["views"]}
    print("Comb03 PhysX contact views", available, flush=True)
    assert VIEWS == set(available)
    assert all(available.values()), available
    for side in ("right", "left"):
        assert result["contacts"][side] > 0
    print("Comb03 contact steps", result["contacts"], flush=True)


def _write_physx_views(receipt):
    from handson.evaluation.native import construct

    env, wrapped, _ = construct(c.TASK_NAME, seed=0, physics_backend="physx")
    with closing(wrapped):
        wrapped.unwrapped._fast_shutdown_on_close = True
        env.reset(seed=0)
        rows = []
        for side, body in sorted(VIEWS):
            view = env._d_hand_contact_views[side, body]
            # The runtime helper also returns zero on a failed native read.
            matrix = view.get_contact_force_matrix(env._sim_dt)
            if hasattr(matrix, "detach"):
                matrix = matrix.detach().cpu().numpy()
            forces = np.asarray(matrix)
            assert forces.size and forces.shape[-1] == 3 and np.isfinite(forces).all()
            assert view.sensor_count > 0 and view.filter_count > 0
            assert forces.size == view.sensor_count * view.filter_count * 3
            rows.append([side, body, bool(env._d_contact_reading(side, body)[1])])
        counts = _exercise_lid_contacts(env)
        # A failed native assertion must leave the parent without a receipt.
        receipt.write_text(json.dumps(dict(views=rows, contacts=counts)))


def _exercise_lid_contacts(env):
    """Move each hand to the lid with ordinary EEF52 actions. This is an unscored sensor check."""
    from scipy.spatial.transform import Rotation
    from handson.eef52 import EEF52Control

    control = EEF52Control(env)
    home = control.state()[0].copy()
    action = home.copy()
    counts = {"right": 0, "left": 0}

    for i, side in enumerate(("right", "left")):
        other = "left" if side == "right" else "right"
        offset = 26 * i
        xyz = slice(offset, offset + 3)
        rotation = slice(offset + 3, offset + 6)
        start = home[xyz].copy()
        initial = Rotation.from_rotvec(home[rotation])
        lid = env._physics_body_pose(c.LID)
        # Leave the fingers extended. Pitch the wrist down and approach
        # vertically. The left hand travels farther to reach the same lid.
        above = np.array([lid[0] - .119, lid[1], max(start[2], lid[2] + .206)])
        low = np.array([*above[:2], lid[2] + .07])
        phases = [
            ("align", above, 65 + 40 * i),
            ("descend", low, 114),
            ("lift", above, 75),
            ("return", start, 65 + 40 * i),
            ("clear", start, 8),
        ]
        for phase, target, steps in phases:
            origin = action[xyz].copy()
            for t in np.linspace(0., 1., steps + 1)[1:]:
                t = t * t * (3. - 2. * t)
                tilt = {"align": t, "return": 1. - t, "clear": 0.}.get(phase, 1.)
                action[xyz] = (1. - t) * origin + t * target
                action[rotation] = (Rotation.from_rotvec([0., .77 * tilt, 0.]) * initial).as_rotvec()
                _, _, terminated, truncated, _ = control.step(action.copy())
                assert not terminated and not truncated
                assert not env._d_hand_object_contact(other, c.LID, .065)
                touching = env._d_hand_object_contact(side, c.LID, .065)
                if phase == "clear":
                    assert not touching
                if touching:
                    counts[side] += 1
                    if phase == "descend":
                        break
    return counts


@pytest.fixture
def synthetic():
    contacts = {}  # hand -> body supplying 1 N

    def view(body, *, filter_patterns, max_contact_data_count):
        side, = filter_patterns
        return SimpleNamespace(
            sensor_count=1, filter_count=1,
            get_contact_force_matrix=lambda dt: [[[float(contacts.get(side) == body), 0, 0]]],
        )

    env = HandsOnDIsaacLabEnv(c.TASK_NAME, launch_isaac=False, image_obs=False, randomize=False)
    with closing(env), pytest.MonkeyPatch.context() as patch:
        env.reset(seed=17)
        sim = SimpleNamespace(create_rigid_contact_view=view)
        patch.setattr(env, "_sim", sim)  # Missing sensors must fail closed even for nearby hands.
        patch.setattr(env, "_stage", object())
        patch.setattr(env, "_robots", {"robot": SimpleNamespace(_physics_sim_view=sim)})
        env._sim_dt = env._physics_dt
        env._d_hand_body_paths = lambda side: [side]
        env._find_rigid_body_prim = lambda body: SimpleNamespace(GetPath=lambda: body)
        env._init_task_specific_runtime()
        env._physics_body_velocity = lambda name: np.zeros(6)
        env._a06_hand_points = lambda side: (
            env._poses[contacts[side]][:3] if side in contacts else np.array([0.7, 0.7, 1.2]),
        )
        yield env, contacts


def test_registration_and_hand_filters(synthetic):
    env, contacts = synthetic
    assert VIEWS <= env._d_hand_contact_views.keys()
    for active in VIEWS:
        contacts.clear()
        contacts.update([active])
        for key in VIEWS:
            assert env._d_contact_reading(*key) == (float(key == active), True)


def _no_success(env, frames=1):
    for _ in range(frames):
        assert not env._compute_success()


@pytest.fixture
def placed(synthetic):
    env, contacts = synthetic
    env._poses[c.BLOCK] = np.array([-0.25, 0.08, 1.0, 1, 0, 0, 0])
    for hands in (("left",), ("left", "right"), ("right",)):
        contacts.clear()
        contacts.update(dict.fromkeys(hands, c.BLOCK))
        _no_success(env, 2)
    contacts.clear()
    env._poses[c.BLOCK] = env._poses[c.BOX].copy()
    env._poses[c.BLOCK][2] -= 0.056389
    _no_success(env, c.A_STABLE_FRAMES - 1)
    assert not env._xy1_a_complete
    _no_success(env)
    assert env._xy1_a_complete
    return env, contacts


def _lift_then_seat(env):
    _no_success(env)
    assert not env._lid_was_moved  # Touch alone cannot qualify.
    env._poses[c.LID][2] += 0.07
    _no_success(env)
    env._poses[c.LID] = env._poses[c.BOX].copy()
    env._poses[c.LID][2] += 0.0845


def test_right_pickup_requires_release_and_stable_closure(placed):
    env, contacts = placed
    contacts["right"] = c.LID
    _lift_then_seat(env)
    assert env._lid_was_moved and env._d_last_metrics["xy1_right_lid_seen"]
    hold = env._success_steps_required()
    _no_success(env, hold)
    assert not env._d_last_metrics["b05_hand_released"]
    contacts.clear()
    env._poses[c.LID][2] += 0.04
    _no_success(env, hold)
    assert not env._d_last_metrics["b05_height_close"]
    env._poses[c.LID][2] -= 0.04
    _no_success(env, hold - 1)
    assert env._compute_success()


@pytest.mark.parametrize("hands", [(), ("left",), ("left", "right")])
def test_closure_without_right_only_pickup_fails(placed, hands):
    env, contacts = placed
    contacts.update(dict.fromkeys(hands, c.LID))
    _lift_then_seat(env)
    contacts.clear()
    _no_success(env, env._success_steps_required())
    assert not env._lid_was_moved


def test_missing_right_view_cannot_use_proximity(placed):
    env, contacts = placed
    env._d_hand_contact_views.pop(("right", c.LID), None)
    contacts["right"] = c.LID
    assert env._d_contact_reading("right", c.LID) == (0.0, False)
    _lift_then_seat(env)
    assert not env._lid_was_moved


if __name__ == "__main__":
    _write_physx_views(Path(sys.argv[1]))
