"""CPU regressions for public physical replay preparation and validation."""
import json
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import physics_driver_adapter as adapter
import physics_runtime
import replay_physics as replay


COMMIT = "a" * 40


class EpisodeInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.marker = "DATASET_NEWTON_V1.json"
        generation = "nvidia_newton_v1"
        self.manifest = {
            "format": "dexjoco.replay_manifest",
            "task": {"name": "a01_fruit_to_bucket"},
            "recording": {"dataset_generation": generation, "newton_physical_replay_available": True,
                          "sim_backend": "isaacsim_newton", "hand_type": "wuji2"},
            "software": {"git": {"commit": COMMIT, "dirty": False}},
        }
        self.meta = {"task_name": "a01_fruit_to_bucket", "episode_id": "fruit-demo",
                     "step_count": 134, "target_label": "pear"}
        self.schema = {"environment_schema": {
            "name": "dexjoco.b03_newton_ground_truth", "version": 3,
            "fields": {name: {"physical_replay": True} for name in (
                "newton_robot_joint_position", "newton_task_rigid_body_state", "newton_substep_robot_joint_target",
            )},
        }}
        (self.root / self.marker).write_text(json.dumps({"dataset_generation": generation}))

    def metadata(self, allow_dirty=False):
        for filename, data in (("replay_manifest.json", self.manifest),
                               ("collection_meta.json", self.meta), ("recording_schema.json", self.schema)):
            (self.root / filename).write_text(json.dumps(data))
        return replay.episode_metadata(self.root, allow_dirty)

    def test_old_manifest_goal_falls_back_to_archived_metadata(self):
        m, _, _ = self.metadata()
        self.assertEqual(m["recording"]["target_label"], "pear")
        self.assertNotIn("target_label", json.loads((self.root / "replay_manifest.json").read_text())["recording"])

    def test_conflicting_labels_rejected(self):
        self.manifest["recording"]["target_label"] = "apple"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.metadata()

    def test_articulated_task_validates_without_free_rigid_bodies(self):
        fields = self.schema["environment_schema"]["fields"]
        fields["newton_task_articulation_root_state"] = fields.pop("newton_task_rigid_body_state")
        self.metadata()
        del fields["newton_task_articulation_root_state"]
        with self.assertRaisesRegex(ValueError, "articulations"):
            self.metadata()

    def test_mixed_episode_identity_and_recording_lengths_rejected(self):
        self.manifest["recording"]["step_count"] = 135
        with self.assertRaisesRegex(ValueError, "step_count"):
            self.metadata()
        del self.manifest["recording"]["step_count"]
        marker = self.root / self.marker
        document = json.loads(marker.read_bytes())
        document["episode_id"] = "other-demo"
        marker.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "episode_id"):
            self.metadata()

    def test_unbounded_trace_threshold_is_rejected(self):
        self.schema["environment_schema"]["fields"]["newton_robot_joint_position"]["replay_atol"] = "Infinity"
        with self.assertRaisesRegex(ValueError, "comparison tolerance"):
            self.metadata()

    def test_modified_worktree_stays_explicit(self):
        self.manifest["software"]["git"]["dirty"] = True
        with self.assertRaisesRegex(ValueError, "modified"):
            self.metadata()
        self.assertTrue(self.metadata(allow_dirty=True)[0]["software"]["git"]["dirty"])

    def test_metadata_accepts_every_published_task_generation(self):
        for task, item in physics_runtime.COLLECTION["tasks"].items():
            with self.subTest(task=task):
                self.manifest["task"]["name"] = self.meta["task_name"] = task
                generation = item["dataset_generation"]
                self.manifest["recording"]["dataset_generation"] = generation
                marker = replay.GENERATION_MARKERS[generation]
                (self.root / marker).write_text(json.dumps({"dataset_generation": generation}))
                self.assertEqual(self.metadata()[0]["task"]["name"], task)

    def test_frozen_source_requires_published_snapshot_hash_and_matching_episode(self):
        name = "p0_02_hold_lever_open_latched_door"
        self.manifest["task"]["name"] = self.meta["task_name"] = name
        self.manifest["software"]["git"] = {"status": "unavailable", "commit": None, "dirty": None}
        self.manifest["recording"]["episode_reset_seed"] = 23
        manifest, _, meta = self.metadata()
        pins = {"verified_sources": {name: {"1" * 64: COMMIT}}}
        receipt = {"provenance": {"source_commit": COMMIT, "source_manifest_sha256": "1" * 64},
                   "frames": 134, "seed": 23, "status": "accepted", "saved_action_exactly_executed": True}
        path = self.root / "fourfinger_verified.json"
        path.write_text(json.dumps(receipt))
        self.assertEqual(replay.recorded_source(self.root, manifest, meta, pins), (COMMIT, "1" * 64))
        for changed in (dict(receipt, seed=24), dict(receipt, provenance=dict(receipt["provenance"], source_commit="b"*40))):
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "receipt"):
                replay.recorded_source(self.root, manifest, meta, pins)

    def test_wrong_commit_task_pair_is_rejected_before_launch(self):
        self.manifest["software"]["git"]["commit"] = next(
            sha for sha, tasks in physics_runtime.SUPPORTED_REVISIONS.items() if self.meta["task_name"] not in tasks
        )
        self.metadata()
        args = SimpleNamespace(episode=self.root, report=self.root.parent / "report.json", allow_dirty_source=False)
        with self.assertRaisesRegex(ValueError, "No released a01_fruit_to_bucket physics runtime"):
            replay.run(args)

    def test_zip_staging_launch_and_report_provenance(self):
        sha = next(sha for sha, tasks in physics_runtime.SUPPORTED_REVISIONS.items() if self.meta["task_name"] in tasks)
        self.manifest["software"]["git"]["commit"] = sha
        self.manifest["software"]["git"]["dirty"] = True
        self.manifest["environment"] = {"variables": {"DEXJOCO_BACKGROUND_MODE": "off"}}
        self.metadata(allow_dirty=True)
        with zipfile.ZipFile(self.root / "replay.zarr.zip", "w") as packed:
            packed.writestr(".zgroup", "{}")
            packed.writestr("data/succeed/.zarray", '{"dtype":"|u1"}')
        # A disposable child stands in for Kit and inspects the actual staged input.
        child = """
import json, os, sys
from pathlib import Path
stage, report = Path(sys.argv[1]), Path(sys.argv[3])
manifest = json.loads((stage / 'replay_manifest.json').read_bytes())
assert sys.argv[2] == '--report' and sys.argv[4:7] == ['--extend-steps', '0', '--render-dir']
assert (stage / 'replay.zarr/data/succeed/.zarray').is_file()
assert manifest['recording']['target_label'] == 'pear'
assert os.environ['DEXJOCO_BACKGROUND_MODE'] == 'off'
cache = Path(os.environ['DEXJOCO_ISAACLAB_CACHE'])
assert cache.parent == stage.parent and cache.name == 'scene-cache'
views = ('main', 'wrist_left', 'wrist_right')
for key in views:
    (Path(sys.argv[7]) / (key + '.mp4')).write_bytes(b'test')
report.write_text(json.dumps(dict(passed=True, replay_commit=manifest['software']['git']['commit'],
                                  exact_render=True, steps_recorded=134, steps_executed=134,
                                  trace_within_tolerance=True, reset_violations={},
                                  state_writes_after_action_start=0, replay_task_success=True,
                                  source_first_success_step=133, replay_first_success_step=133,
                                  videos={'frames': dict.fromkeys(views, 134)})))
"""
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            args = SimpleNamespace(episode=self.root, report=work / "report.json", bundle=work / "bundle.zip",
                                   cache=work / "cache", allow_dirty_source=True, toolchain=None,
                                   overlay=None, lab=work / "lab", render_dir=work / "videos", render=False)

            def run_child(source, argv, **kwargs):
                self.assertEqual(source, work)
                self.assertEqual(kwargs["lab"], args.lab)
                return [sys.executable, "-c", child, *argv[1:]], os.environ.copy()

            with patch("physics_runtime.materialize", return_value=work), patch("physics_toolchain.command", run_child):
                self.assertEqual(replay.run(args), 0)
            report = json.loads(args.report.read_bytes())
            self.assertEqual(report["recorded_target_label"], "pear")
            self.assertEqual(report["environment_schema_version"], 3)
            self.assertEqual(report["runtime_bundle_sha256"], physics_runtime.PIN.read_text().split()[0])
            self.assertEqual(report["episode_id"], "fruit-demo")
            self.assertTrue(report["videos_complete"])
            self.assertEqual(report["verification_mode"], "clean_commit_comparison_for_modified_recording")
            self.assertFalse(report["certification_eligible"])
        self.assertFalse((self.root / "replay.zarr").exists())

    def test_nonfinite_simulator_error_can_be_saved_as_valid_json(self):
        raw = self.root / "error.json"
        raw.write_text('{"error": Infinity}')
        value = replay.read_object(raw, simulator_report=True)
        replay.write_report(raw, value)
        self.assertEqual(json.loads(raw.read_bytes()), {"error": "Infinity"})

    def test_unregistered_physics_array_codec_is_rejected_before_zarr_reads_data(self):
        with zipfile.ZipFile(self.root / "replay.zarr.zip", "w") as packed:
            packed.writestr(".zgroup", "{}")
            packed.writestr("data/succeed/.zarray", '{"dtype":"|u1","filters":[{"id":"custom-codec"}]}')
        with self.assertRaisesRegex(ValueError, "Unsupported dtype or codec"):
            replay.prepare_episode(self.root, self.root / "staged", self.manifest, self.schema)

    def test_release_zip_layouts(self):
        for prefix in ("", "replay.zarr/"):
            with self.subTest(prefix=prefix):
                archive = self.root / "episode.zip"
                with zipfile.ZipFile(archive, "w") as packed:
                    packed.writestr(prefix + ".zgroup", "{}")
                    packed.writestr(prefix + "data/succeed/.zarray", "{}")
                target = self.root / ("nested" if prefix else "flat")
                replay.unpack_zarr(archive, target)
                self.assertTrue((target / "data/succeed/.zarray").is_file())

    def test_unsafe_zip_member_rejected(self):
        archive = self.root / "episode.zip"
        with zipfile.ZipFile(archive, "w") as packed:
            packed.writestr(".zgroup", "{}")
            packed.writestr("../outside", "not a zarr chunk")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            replay.unpack_zarr(archive, self.root / "zarr")
        self.assertFalse((self.root / "outside").exists())

    def test_wrapped_zip_rejects_absolute_path_after_root_and_aliases(self):
        for filename in ("replay.zarr//outside", "replay.zarr/data/./succeed/.zarray"):
            with self.subTest(filename=filename):
                archive = self.root / "episode.zip"
                with zipfile.ZipFile(archive, "w") as packed:
                    packed.writestr("replay.zarr/.zgroup", "{}")
                    packed.writestr(filename, "{}")
                with self.assertRaisesRegex(ValueError, "Unsafe"):
                    replay.unpack_zarr(archive, self.root / ("tmp-" + str(len(filename))))


class DriverTests(unittest.TestCase):
    def test_pbr_uses_collector_catalog_order_and_records_the_bound_material(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            module = root / "dexjoco/sim"
            module.mkdir(parents=True)
            (module / "table_materials.py").write_text('''
from contextlib import nullcontext
from pathlib import Path
def recorded_table_appearance(episode):
    return {"bindings": {"/table": ["/task/table"]}}
def table_render_context(episode, mode):
    assert mode == "recorded"
    return nullcontext()
def available_table_textures():
    return (Path("archived-color.jpg"),) * 2
def material_catalog():
    return [{"maps":{"color":name}} for name in ("metal/Metal_Color.jpg", "wood/Wood_Color.jpg")]
def author_table_material(stage, path, *, texture):
    assert str(texture) == "archived-color.jpg"
''')
            driver = root / "driver.py"
            driver.write_text('''
from dexjoco.sim import table_materials as table
pool = table.available_table_textures()
table.author_table_material(None, "/table", texture=pool[0])
table.author_table_material(None, "/table", texture=pool[1])
''')
            receipt = root / "receipt.json"
            subprocess.run([sys.executable, adapter.__file__, str(receipt), str(driver), str(root)], check=True)
            self.assertEqual(json.loads(receipt.read_bytes()), {"/table": "Wood_Color.jpg"})

    def test_generated_driver_replays_recorded_goal_and_revision(self):
        original = '''def _apply_recorded_environment(manifest, **kwargs):
    pass

def rigid_state_errors(actual, expected):
    pass

def _git_head():
    return ""

def reset(env, recording):
    observation, _info = env.reset(seed=int(recording["episode_reset_seed"]))
    return observation

def replay(manifest, args, step_count, task_name, raw_env):
    source = {}
    source_succeed = None
    def snapshot(index: int, *, after):
        return {}
    comparator = TraceComparator({})
    if args.render_dir is not None:
        _force_live_recording_cameras()
    if raw_env:
        env = get_environment(
            render_mode=render_mode,
        )
        for index in range(step_count):
            after = snapshot(index, after=True)
            poses = [observation["newton_task_rigid_body_state"], reference["newton_task_rigid_body_state"],
                     next_observation["newton_task_rigid_body_state"], after["newton_task_rigid_body_state"]]
'''
        source = adapter.adapt_driver(original, COMMIT)
        ns = {"Path": Path}
        exec(source, ns)

        class Scene:
            def reset(self, **kwargs):
                return kwargs, None

        self.assertEqual(ns["reset"](Scene(), {"episode_reset_seed": 10, "target_label": "pear"}),
                         {"seed": 10, "target_label": "pear"})
        self.assertEqual(ns["reset"](Scene(), {"episode_reset_seed": 10}), {"seed": 10})
        self.assertEqual(ns["_git_head"](), COMMIT)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_snapshot_preserves_success_state_and_contacts_declared_by_task(self):
        import numpy as np

        class Group(dict):
            def array_keys(self):
                return self.keys()

        data = Group({name: np.array([v]) for name, v in {
            "bc017_hidden_state": 1, "next_bc017_hidden_state": 2,
            "newton_substep_robot_joint_target": 3, "next_newton_substep_robot_joint_target": 4,
            "action": 5,
        }.items()})
        snapshot = adapter._physics_snapshots(data, {"bc017_hidden_state": {"physical_replay": True}})
        self.assertEqual(snapshot(0, after=False), {"bc017_hidden_state": 1, "newton_substep_robot_joint_target": 3})
        self.assertEqual(snapshot(0, after=True), {"bc017_hidden_state": 2, "newton_substep_robot_joint_target": 4})

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "run with the simulator toolchain's NumPy")
    def test_rigid_comparator_accepts_sign_and_padding_but_rejects_invalid_state(self):
        import numpy as np

        expected = np.zeros((2, 13), dtype=float)
        expected[0, 3] = 1.0
        live = expected.copy()
        live[0, 3] = -1.0
        live[0, 0] = 0.0003
        errors = adapter.rigid_state_errors(live, expected)
        self.assertEqual(errors["quaternion_angle_rad"], 0.0)
        self.assertAlmostEqual(errors["position_m"], 0.0003)
        live[1, 3] = 1.0
        with self.assertRaisesRegex(ValueError, "quaternion"):
            adapter.rigid_state_errors(live, expected)
        for a, b in ((live, expected.copy()), (expected.copy(), live)):
            b[0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                adapter.rigid_state_errors(a, b)
            b[0, 0] = np.inf
            with self.assertRaisesRegex(ValueError, "finite"):
                adapter.rigid_state_errors(b, a)

    def test_recorded_paths_do_not_set_process_environment(self):
        recorded = {
            "PYTHONPATH": "/collector/site", "DEXJOCO_ISAACSIM_NEWTON_PYTHON": "/collector/python",
            "DEXJOCO_ISAAC_STARTUP_READY_FILE": "/collector/status", "DEXJOCO_ISAACLAB_ARM_IK_BACKEND": "dls",
        }
        with patch.dict(os.environ, {}, clear=True):
            adapter._apply_recorded_environment({"environment": {"variables": recorded}},
                                                source_root=Path("/runtime"), live_cameras=False)
            for ignored in list(recorded)[:3]:
                self.assertNotIn(ignored, os.environ)
            self.assertEqual(os.environ["DEXJOCO_ISAACLAB_ARM_IK_BACKEND"], "dls")
            self.assertEqual(os.environ["DEXJOCO_ROOT"], "/runtime")

    def test_match_requires_same_success_step_complete_trace_and_zero_writes(self):
        report = {"passed": True, "replay_commit": COMMIT, "exact_render": True,
                  "steps_recorded": 134, "steps_executed": 134,
                  "trace_within_tolerance": True, "reset_violations": {}, "state_writes_after_action_start": 0,
                  "replay_task_success": True, "source_first_success_step": 133, "replay_first_success_step": 133}
        self.assertTrue(replay.passed(report, COMMIT, 134))
        for key, bad in (("steps_executed", 133), ("state_writes_after_action_start", 1),
                         ("replay_first_success_step", 130), ("reset_violations", {"position": 1}),
                         ("exact_render", False), ("extended_hold_success_after_steps", 2)):
            with self.subTest(key=key):
                self.assertFalse(replay.passed(dict(report, **{key: bad}), COMMIT, 134))


if __name__ == "__main__":
    unittest.main()
