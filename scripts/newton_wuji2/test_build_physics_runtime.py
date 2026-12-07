"""Release scope regressions for the collector snapshot exporter."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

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

    def test_shared_module_imports_follow_conditions_and_control_methods(self):
        package = "dexjoco/dexjoco/"
        shared = "sim/isaaclab/newton_ground_truth.py"
        dependency = "data/newton_tactile.py"
        layout = "sim/isaaclab/d09_newton_layout.py"
        helper = "sim/isaaclab/scene_helper.py"
        contacts = "sim/isaaclab/newton_contact_reduction.py"
        fingerprint = "scripts/record_demos_zarr.py"
        blobs = {
            package + shared: (b"from ...data import newton_tactile\ndef contacts():\n    from . import newton_contact_reduction\n"
                               b"def spawn(use_layout):\n    if use_layout:\n        from . import d09_newton_layout\n"),
            package + dependency: b"pass", package + layout: b"from .scene_helper import load",
            package + helper: b"def load(): pass",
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
        self.assertIn(package + layout, found)
        self.assertIn(package + helper, found)

    def test_scene_loader_follows_module_names_built_by_a_literal_prefix_wrapper(self):
        source = b"""
def load_scene(name):
    return importlib.import_module('taskdev.tasks.as019.' + name)

scene = load_scene('scene_contract')
"""
        with patch.object(builder, "git", return_value=source):
            imports = builder.module_imports(None, "test-wrapper", "dexjoco/dexjoco/sim/scene.py")
        self.assertIn("taskdev/tasks/as019/scene_contract", imports)

    def test_registry_prefers_task_specific_scene_before_family_default(self):
        stem = "dexjoco/dexjoco/sim/isaaclab/task_preview.py"
        task = "b320_as013_utility_knife_body_stabilized_blade_slide"
        scene = "arena_arm_hand_c_tool_interactions_rokae_wuji1.xml"
        with patch.object(builder, "git", return_value=f"SCENES = {{{task!r}: {scene!r}}}".encode()):
            self.assertEqual(builder.task_scene(None, {stem: (0o644, "test-oid")}, task), scene)
        self.assertEqual(builder.task_scene(None, {}, "b320_cup_stabilized_faucet_open"),
                         "arena_arm_hand_b320_bimanual_benchmark_rokae_wuji1.xml")

    def test_salt_pepper_scene_reuses_the_laptop_task_kitchen(self):
        laptop_assets = "taskdev/tasks/bench320_fu015_laptop_base_stabilized_open/assets/"
        kitchen = laptop_assets + "modern_kitchen_visthetique/"
        roots = builder.scene_assets(["b320_synchronized_salt_pepper_placement"])
        for leaf in ("modern_kitchen_visual.usd", "modern_kitchen_visual.conversion.json",
                     "textures/kitchen.jpg", "LICENSE.txt", "SOURCE.md"):
            path = kitchen + leaf
            self.assertTrue(path.startswith(roots) and builder.is_scene_resource(path))
        self.assertFalse((laptop_assets + "laptop/laptop.usd").startswith(roots))
        self.assertFalse((kitchen + "modern_kitchen_visual.usd").startswith(builder.scene_assets([builder.A01])))

    def test_task_specific_dynamic_assets_and_source_fingerprints(self):
        selected = builder.scene_assets(["b320_as019_screwdriver_safe_orientation_handover"])
        taskdev = "taskdev/tasks/bench320_as019_screwdriver_safe_orientation_handover/"
        self.assertTrue((taskdev + "scene_runtime.py").startswith(selected))
        self.assertTrue((taskdev + "assets/driver/runtime/screwdriver.usd").startswith(selected))
        self.assertFalse((taskdev + "evidence/working-copy.json").startswith(selected))
        self.assertTrue(builder.is_scene_resource("dexjoco/dexjoco/sim/envs/usd/b320_bimanual_benchmark/assets/example/.thumbs/256.png"))
        self.assertFalse(builder.is_scene_resource(taskdev + "assets/driver/source/sculpt.blend"))
        self.assertTrue(builder.is_scene_resource(taskdev + "assets/driver/source/license.txt"))
        rope = "dexjoco/dexjoco/sim/envs/usd/g06_softmimicgen_rope/Props/Rope/Rope.usd"
        self.assertTrue(rope.startswith(builder.scene_assets(["c10_two_stage_charging"])))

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

    def test_scene_manifests_resolve_both_recorded_conversion_archive_formats(self):
        manifest = "taskdev/tasks/as019/assets/polyhaven_screwdriver/asset_manifest.json"
        archive = str(Path(manifest).parent / "source" / "flathead_screwdriver_4k.gltf.zip")
        digest = "a" * 64
        for key, value in (("archive_path", archive), ("archive_name", Path(archive).name)):
            with self.subTest(key=key):
                self.assertEqual(builder.manifest_archive(manifest, {"provenance": {
                    key: value, "archive_sha256": digest}}), (archive, digest))
        self.assertIsNone(builder.manifest_archive(manifest, {}))
        with self.assertRaisesRegex(ValueError, "Invalid conversion archive"):
            builder.manifest_archive(manifest, {"provenance": {"archive_name": "../unrelated", "archive_sha256": digest}})

    def test_bundle_installs_the_verified_as019_source_archive(self):
        task = "b320_as019_screwdriver_safe_orientation_handover"
        directory = "taskdev/tasks/bench320_as019_screwdriver_safe_orientation_handover/assets/tool/"
        source = directory + "source/screwdriver.gltf.zip"
        manifest = directory + "asset_manifest.json"
        contents = b"converted model input"
        digest = hashlib.sha256(contents).hexdigest()
        provenance = {"archive_path": source, "archive_sha256": digest}
        entries = {source: (0o644, "asset-blob"), manifest: (0o644, "manifest-blob")}

        def read_git(repo, command, *args):
            if command == "cat-file":
                return contents if args[-1] == "asset-blob" else json.dumps({"provenance": provenance}).encode()
            return b"historical source"

        with tempfile.TemporaryDirectory() as tmp, patch.object(builder, "git", side_effect=read_git), \
                patch.object(builder, "git_tree", return_value=entries), patch.object(builder, "runtime_sources", return_value=()), \
                patch.object(builder, "xml_closure", return_value=()), patch.object(builder, "adapt_driver", return_value="# driver"):
            destination = Path(tmp) / "bundle.zip"
            builder.build(Path(tmp), Path(tmp), destination, {"revision": [task]})
            with ZipFile(destination) as bundled:
                entry = json.loads(bundled.read("index.json"))["revisions"]["revision"]["files"][source]
                self.assertEqual(entry, [digest, 0o644])
                self.assertEqual(bundled.read("objects/" + digest), contents)
            provenance["archive_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Conversion archive digest"):
                builder.build(Path(tmp), Path(tmp), destination, {"revision": [task]})


if __name__ == "__main__":
    unittest.main()
