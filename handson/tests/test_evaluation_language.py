import json
from pathlib import Path
import random

from handson.tasks import language
from handson.tasks.registry import ASSETS


def test_every_published_goal_has_the_original_language_split():
    goals = json.loads((ASSETS / 'goals.json').read_text())
    bank = language.bank()
    assert set(bank['tasks']) == set(goals)
    for task, entries in goals.items():
        for entry in entries:
            matches = [row for row in bank['tasks'][task]['goals'] if row['values'] == entry['values']]
            assert len(matches) == 1
            row = matches[0]
            assert row['canonical'] == entry['canonical']
            assert len(row['train']) == 32 and len(row['heldout']) == 8
            assert not set(row['train']) & set(row['heldout'])


def test_language_draw_is_repeatable_and_does_not_consume_environment_rng():
    task = 't26_place_fruit_in_bucket'
    goal = {'fruit': 'apple'}
    before = random.getstate()
    draws = [language.sample(task, goal, seed) for seed in range(100)]
    assert random.getstate() == before
    assert draws == [language.sample(task, goal, seed) for seed in range(100)]
    assert any(row['prompt_variant'] == 'canonical' for row in draws)
    assert any(row['prompt_variant'].startswith('train_') for row in draws)
    assert all(not row['heldout_in_production'] for row in draws)


def test_t17_roles_and_thresholds_match_the_latch_and_panel():
    import re
    from handson.sim.isaaclab import p002_contract as latch
    from handson.sim.isaaclab.p002_collection_env import _P002_SUCCESS_CONDITION_DISPLAY_LABELS

    task = "t17_open_latched_door"
    goal, = language.bank()["tasks"][task]["goals"]
    assert goal["goal_id"] == "40d9f32907c0d9efa9524bb5ef4cb6bb1b81a9fa79abf4fc8249078792906586"
    public = language.allowed_prompts(task)
    assert len(public) == 33
    assert public.isdisjoint(goal["heldout"])
    assert latch.HANDLE_PRESS_DWELL_STEPS == 5
    for prompt in public.union(goal["heldout"]):
        assert re.findall(r"(left|right) hand", prompt) == ["right", "left"]
        assert "five frames" in prompt.lower()
        assert f"at least {latch.HANDLE_PRESS_DEG:g} degrees" in prompt
        assert re.findall(r"(\d+) degrees", prompt) == [
            f"{latch.HANDLE_PRESS_DEG:g}", f"{latch.TARGET_DOOR_DEG:g}"]
        assert prompt.index("lever") < prompt.index("25 degrees") < prompt.index("door")
    assert "25 deg" in _P002_SUCCESS_CONDITION_DISPLAY_LABELS["p002_unlatched"]
    assert "45 deg" in _P002_SUCCESS_CONDITION_DISPLAY_LABELS["p002_target"]
