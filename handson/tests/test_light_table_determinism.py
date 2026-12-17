"""Unit tests for deterministic USD light-table and competing DomeLight registration."""
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from handson.evaluation.cameras import canonicalize_stage_lights, register_room_domes


class _FakeLightPrim:
    def __init__(self, path, *, is_dome=False, active=True):
        self._path = path
        self._is_dome = is_dome
        self._active = active

    def GetPath(self):
        return self._path

    def HasAPI(self, schema):
        return schema == "LightAPI"

    def IsA(self, schema):
        return schema == "DomeLight" and self._is_dome

    def IsActive(self):
        return self._active

    def SetActive(self, value):
        self._active = bool(value)


class _FakeTexture:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.history = []

    def get_updates_enabled(self):
        return self.enabled

    def set_updates_enabled(self, value):
        self.enabled = bool(value)
        self.history.append(self.enabled)


class LightTableDeterminismTests(unittest.TestCase):
    def test_canonicalize_stage_lights_sorts_by_path_and_caches_per_stage(self):
        b = _FakeLightPrim("/World/B_Light")
        a = _FakeLightPrim("/World/A_Light")
        inactive = _FakeLightPrim("/World/0_Inactive", active=False)
        prims = [b, inactive, a]

        snapshots = []

        def render():
            snapshots.append([(p.GetPath(), p.IsActive()) for p in (a, b)])

        stage = SimpleNamespace(
            GetRootLayer=lambda: SimpleNamespace(identifier="stage://test"),
            GetPrimAtPath=lambda _path: None,
        )
        env = SimpleNamespace(_stage=stage, _sim=SimpleNamespace(render=render), _path_tracing_capture=False)
        textures = {"main": _FakeTexture(True), "wrist_left": _FakeTexture(False)}

        fake_usd = types.SimpleNamespace(PrimRange=types.SimpleNamespace(Stage=lambda _s: prims))
        fake_usdlux = types.SimpleNamespace(LightAPI="LightAPI", DomeLight="DomeLight")
        fake_pxr = types.SimpleNamespace(Usd=fake_usd, UsdLux=fake_usdlux)

        with patch.dict(sys.modules, {"pxr": fake_pxr}):
            canonicalize_stage_lights(env, textures)
            # Second call on the same stage and active light set is a no-op.
            canonicalize_stage_lights(env, textures)

        self.assertEqual(
            snapshots,
            [
                [("/World/A_Light", False), ("/World/B_Light", False)],
                [("/World/A_Light", True), ("/World/B_Light", False)],
                [("/World/A_Light", True), ("/World/B_Light", True)],
            ],
        )
        self.assertFalse(inactive.IsActive())
        self.assertTrue(textures["main"].enabled)
        self.assertFalse(textures["wrist_left"].enabled)

    def test_register_room_domes_skips_single_inherited_dome_and_orders_multiple(self):
        def run_case(inherited_count):
            ambient = _FakeLightPrim("/World/HandsOnAppearance/Room/Lights/Ambient", is_dome=True)
            dark = [_FakeLightPrim(f"/World/OldDome{i}", is_dome=True) for i in range(inherited_count)]
            lights = [ambient, *dark]
            frames = []
            tex = _FakeTexture(False)

            def render():
                self.assertTrue(tex.enabled)
                frames.append(tuple(p.IsActive() for p in lights))

            stage = SimpleNamespace(GetPrimAtPath=lambda path: ambient if path == ambient.GetPath() else None)
            env = SimpleNamespace(
                _stage=stage,
                _sim=SimpleNamespace(render=render),
                default_appearance_report={"room": {"inherited_lights_disabled": [p.GetPath() for p in dark]}},
            )
            fake_pxr = types.SimpleNamespace(UsdLux=types.SimpleNamespace(DomeLight="DomeLight"))
            with patch.dict(sys.modules, {"pxr": fake_pxr}):
                register_room_domes(env, tex, lights)
            self.assertTrue(all(p.IsActive() for p in lights))
            return frames

        self.assertEqual(run_case(1), [])
        self.assertEqual(
            run_case(2),
            [(False, False, False)] * 3
            + [(False, True, False)] * 3
            + [(False, True, True)] * 3
            + [(True, True, True)] * 3,
        )


if __name__ == "__main__":
    unittest.main()
