"""Unit tests for deterministic single-threaded startup and uncached path tracing."""
import ast
import inspect
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from handson.evaluation import cameras, cli
from handson.sim.isaaclab import room_appearance


class DeterministicRuntimeTests(unittest.TestCase):
    def test_worker_environment_overrides_thread_and_hash_seed_vars(self):
        base = {
            "PYTHONHASHSEED": "random",
            "PXR_WORK_THREAD_LIMIT": "32",
            "OPENBLAS_NUM_THREADS": "16",
            "VK_TLAS_SORT_MODE": "asc",
            "XDG_DATA_DIRS": "/tmp/vk:/usr/share",
        }
        env = cli.worker_environment(base)
        self.assertEqual(env["PYTHONHASHSEED"], "0")
        self.assertEqual(env["PXR_WORK_THREAD_LIMIT"], "1")
        self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")
        self.assertEqual(env["VK_TLAS_SORT_MODE"], "asc")
        self.assertEqual(env["XDG_DATA_DIRS"], "/tmp/vk:/usr/share")
        # Does not mutate caller's mapping.
        self.assertEqual(base["PYTHONHASHSEED"], "random")

    def test_cli_spawns_worker_with_deterministic_environment(self):
        captured = {}

        class FakeWorker:
            stdout = io.StringIO("")
            returncode = 0

            def wait(self):
                return 0

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = kwargs.get("env")
            out_idx = cmd.index("--output")
            out_dir = Path(cmd[out_idx + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "RESULT.json").write_text("{}\n")
            return FakeWorker()

        task_name = "t12_load_and_start_microwave"
        fake_tasks = types.ModuleType("handson.tasks")
        fake_tasks.CONFIG_MAPPING = {task_name: object}
        fake_policies = types.ModuleType("handson.policies")
        fake_profiles = types.ModuleType("handson.policies.profiles")
        fake_profiles.PROFILES = {}
        fake_profiles.execution_settings = lambda _model: {}
        fake_policies.profiles = fake_profiles
        fake_robots = types.ModuleType("handson.robots")
        fake_assets = types.ModuleType("handson.robots.assets")
        fake_assets.require_benchmark_assets = lambda: None
        fake_robots.assets = fake_assets
        fake_backends = types.ModuleType("handson.evaluation.backends")
        fake_backends.BACKENDS = ("physx",)
        fake_backends.supported_tasks = lambda _b: [task_name]
        fake_backends.validate_task = lambda _t, _b: None
        fake_variants = types.ModuleType("handson.evaluation.paper_variants")
        fake_variants.load = lambda _t, _v, _b: None

        stub_modules = {
            "handson.tasks": fake_tasks,
            "handson.policies": fake_policies,
            "handson.policies.profiles": fake_profiles,
            "handson.robots": fake_robots,
            "handson.robots.assets": fake_assets,
            "handson.evaluation.backends": fake_backends,
            "handson.evaluation.paper_variants": fake_variants,
        }

        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "episode"
            argv = [
                "evaluation",
                "--task",
                task_name,
                "--diagnostic-steps",
                "90",
                "--output",
                str(output),
            ]
            with (
                patch.dict(sys.modules, stub_modules),
                patch.dict(os.environ, {"PYTHONHASHSEED": "random", "PXR_WORK_THREAD_LIMIT": "16"}, clear=False),
                patch("sys.argv", argv),
                patch.object(cli.subprocess, "Popen", side_effect=fake_popen),
            ):
                cli.main()

        self.assertIn("--worker", captured["cmd"])
        self.assertIsInstance(captured["env"], dict)
        self.assertEqual(captured["env"]["PYTHONHASHSEED"], "0")
        self.assertEqual(captured["env"]["PXR_WORK_THREAD_LIMIT"], "1")
        self.assertEqual(captured["env"]["OPENBLAS_NUM_THREADS"], "1")

    def test_install_launcher_sets_limit_cpu_threads_after_config_whitelist(self):
        created_configs = []

        class FakeAppLauncher:
            # Mirror Isaac Lab's whitelist, which intentionally omits limit_cpu_threads.
            _SIM_APP_CFG_TYPES = {"headless": bool, "enable_cameras": bool}

            def __init__(self, launcher_args=None, **kwargs):
                args = dict(launcher_args or {})
                args.update(kwargs)
                self._sim_app_config = {
                    k: args[k] for k in self._SIM_APP_CFG_TYPES.keys() & args.keys()
                }
                self._create_app()

            def _create_app(self):
                created_configs.append(dict(self._sim_app_config))

        fake_app_mod = types.ModuleType("isaaclab.app")
        fake_app_mod.AppLauncher = FakeAppLauncher
        fake_pkg = types.ModuleType("isaaclab")
        fake_pkg.app = fake_app_mod

        with (
            patch.dict(sys.modules, {"isaaclab": fake_pkg, "isaaclab.app": fake_app_mod}),
            patch.dict(os.environ, {"PXR_WORK_THREAD_LIMIT": "32", "OPENBLAS_NUM_THREADS": "8"}, clear=False),
        ):
            cameras.install_launcher("physx")
            self.assertEqual(os.environ["PXR_WORK_THREAD_LIMIT"], "1")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "1")
            FakeAppLauncher({"headless": True})

        self.assertEqual(len(created_configs), 1)
        self.assertTrue(created_configs[0]["headless"])
        self.assertTrue(created_configs[0]["enable_cameras"])
        self.assertEqual(created_configs[0]["limit_cpu_threads"], 1)

    def test_room_appearance_disables_pathtracing_cache_and_verifies_it(self):
        tree = ast.parse(inspect.getsource(room_appearance.apply))
        set_calls = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set"
                and len(node.args) == 2
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and isinstance(node.args[1], ast.Constant)
            ):
                set_calls[node.args[0].value] = node.args[1].value
        self.assertIs(set_calls.get("/rtx/pathtracing/cached/enabled"), False)
        self.assertNotIn("/rtx/hydra/faceCulling/enabled", set_calls)
        self.assertNotIn("/rtx/pathtracing/optixDenoiser/enabled", set_calls)

        class FakeSettings:
            def __init__(self, values):
                self._values = values

            def get(self, key):
                return self._values.get(key)

        fake_values = {
            "/rtx/rendermode": "PathTracing",
            "/rtx/pathtracing/spp": 32,
            "/rtx/pathtracing/totalSpp": 32,
            "/rtx/pathtracing/cached/enabled": False,
        }
        fake_carb_settings = types.ModuleType("carb.settings")
        fake_carb_settings.get_settings = lambda: FakeSettings(fake_values)
        fake_carb = types.ModuleType("carb")
        fake_carb.settings = fake_carb_settings
        fake_pxr = types.ModuleType("pxr")
        fake_pxr.UsdShade = object()

        receipt = {
            "bindings": {},
            "state_signature": "sig",
            "inherited_lights_disabled": [],
            "profile": {"spp": 32},
        }
        with (
            patch.dict(sys.modules, {"carb": fake_carb, "carb.settings": fake_carb_settings, "pxr": fake_pxr}),
            patch.object(room_appearance, "state_signature", return_value="sig"),
        ):
            report = room_appearance.verify(stage=object(), receipt=receipt)
            self.assertEqual(report["pathtracing_spp"], 32)

            fake_values["/rtx/pathtracing/cached/enabled"] = True
            with self.assertRaises(AssertionError):
                room_appearance.verify(stage=object(), receipt=receipt)


if __name__ == "__main__":
    unittest.main()
