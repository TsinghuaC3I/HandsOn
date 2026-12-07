"""Release scope regressions for the collector snapshot exporter."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import build_physics_runtime as builder


class SourceScopeTests(unittest.TestCase):
    def test_collects_task_imports_and_recorded_fingerprint_files(self):
        prefix = "dexjoco/dexjoco/"
        common = prefix + "sim/isaaclab/abc_collection_env.py"
        task = prefix + "tasks/a01_fruit_to_bucket/config.py"
        fingerprint = "scripts/record_demos_zarr.py"
        other_task = prefix + "tasks/other/config.py"
        unrelated = prefix + "sim/isaaclab/unrelated_project.py"
        init = prefix + "tasks/__init__.py"
        files = {name: (0o644, name) for name in (common, task, fingerprint, other_task, unrelated, init)}
        modules = {
            "shared": [common.removeprefix(prefix)],
            builder.A01: [task.removeprefix(prefix)],
            builder.C05: [other_task.removeprefix(prefix)],
        }
        identity = f"_B03_PHYSICS_SOURCE_PATHS = ({fingerprint!r},)"
        with patch.object(builder, "git", return_value=identity.encode()):
            selected = builder.runtime_sources(None, "revision", files, [builder.A01], modules)
        self.assertEqual(selected, {common, task, fingerprint, init})
        self.assertFalse(builder.select(unrelated, [builder.A01]))
        self.assertFalse(builder.select(other_task, [builder.A01]))

    def test_shared_module_eager_imports_follow_the_recorded_revision(self):
        package = "dexjoco/dexjoco/"
        shared = "sim/isaaclab/newton_ground_truth.py"
        dependency = "data/newton_tactile.py"
        optional = "data/other_task.py"
        contacts = "sim/isaaclab/newton_contact_reduction.py"
        fingerprint = "scripts/record_demos_zarr.py"
        blobs = {
            package + shared: (b"from ...data import newton_tactile\ndef contacts():\n    from . import newton_contact_reduction\n"
                               b"def unrelated():\n    from ...data import other_task\n"),
            package + dependency: b"pass", package + optional: b"pass",
            package + contacts: b"pass", fingerprint: b"pass",
        }
        tree = {name: (0o644, name) for name in blobs}

        def read(_repo, command, *args):
            if command == "show":
                return f"_B03_PHYSICS_SOURCE_PATHS = ({fingerprint!r},)".encode()
            return blobs[args[-1]]

        with patch.object(builder, "git", side_effect=read):
            found = builder.runtime_sources(None, "revision", tree, [], {"shared": [shared]})
        self.assertIn(package + dependency, found)
        self.assertIn(package + contacts, found)
        self.assertNotIn(package + optional, found)

    def test_registry_prefers_task_specific_scene_before_family_default(self):
        stem = "dexjoco/dexjoco/sim/isaaclab/task_preview.py"
        task = "b320_as013_utility_knife_body_stabilized_blade_slide"
        scene = "arena_arm_hand_c_tool_interactions_rokae_wuji1.xml"
        with patch.object(builder, "git", return_value=f"SCENES = {{{task!r}: {scene!r}}}".encode()):
            self.assertEqual(builder.task_scene(None, {stem: (0o644, "test-oid")}, task), scene)
        self.assertEqual(builder.task_scene(None, {}, "b320_cup_stabilized_faucet_open"),
                         "arena_arm_hand_b320_bimanual_benchmark_rokae_wuji1.xml")

    def test_task_specific_dynamic_assets_and_source_fingerprints(self):
        selected = builder.scene_assets(["b320_as019_screwdriver_safe_orientation_handover"])
        taskdev = "taskdev/tasks/bench320_as019_screwdriver_safe_orientation_handover/"
        self.assertTrue((taskdev + "scene_runtime.py").startswith(selected))
        self.assertTrue((taskdev + "assets/driver/runtime/screwdriver.usd").startswith(selected))
        self.assertFalse((taskdev + "evidence/working-copy.json").startswith(selected))
        self.assertTrue(builder.is_scene_resource("dexjoco/dexjoco/sim/envs/usd/b320_bimanual_benchmark/assets/example/.thumbs/256.png"))
        self.assertFalse(builder.is_scene_resource(taskdev + "assets/driver/source/sculpt.blend"))
        self.assertTrue(builder.is_scene_resource(taskdev + "assets/driver/source/license.txt"))

    def test_allowlist_only_names_python_sources(self):
        modules = json.loads(Path(builder.__file__).with_name("physics_runtime_modules.json").read_text())
        self.assertIn("shared", modules)
        supported = {task for tasks in builder.SUPPORTED_REVISIONS.values() for task in tasks}
        self.assertTrue(set(modules).difference({"shared"}).issubset(supported))
        for names in modules.values():
            self.assertEqual(names, sorted(set(names)))
            for name in names:
                self.assertFalse(Path(name).is_absolute())
                self.assertNotIn("..", Path(name).parts)
                self.assertTrue(name.endswith(".py"))


if __name__ == "__main__":
    unittest.main()
