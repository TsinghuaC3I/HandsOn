"""CPU regressions for public physical replay preparation and validation."""
import json
import importlib.util
import os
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

    def test_wrong_commit_task_pair_is_rejected_before_launch(self):
        self.manifest["software"]["git"]["commit"] = next(
            sha for sha, tasks in physics_runtime.SUPPORTED_REVISIONS.items() if tasks == (physics_runtime.B03,)
        )
        self.metadata()
        args = SimpleNamespace(episode=self.root, report=self.root.parent / "report.json", allow_dirty_source=False)
        with self.assertRaisesRegex(ValueError, "No released a01_fruit_to_bucket physics runtime"):
            replay.run(args)

    def test_zip_staging_launch_and_report_provenance(self):
        sha = next(sha for sha, tasks in physics_runtime.SUPPORTED_REVISIONS.items() if physics_runtime.A01 in tasks)
        self.manifest["software"]["git"]["commit"] = sha
        self.manifest["software"]["git"]["dirty"] = True
        self.metadata(allow_dirty=True)
        with zipfile.ZipFile(self.root / "replay.zarr.zip", "w") as packed:
            packed.writestr(".zgroup", "{}")
            packed.writestr("data/succeed/.zarray", '{"dtype":"|u1"}')
        # A disposable child stands in for Kit and inspects the actual staged input.
        child = """
import json, sys
from pathlib import Path
stage, report = Path(sys.argv[1]), Path(sys.argv[3])
manifest = json.loads((stage / 'replay_manifest.json').read_bytes())
assert sys.argv[2] == '--report' and sys.argv[4:] == ['--extend-steps', '0']
assert (stage / 'replay.zarr/data/succeed/.zarray').is_file()
assert manifest['recording']['target_label'] == 'pear'
report.write_text(json.dumps(dict(passed=True, replay_commit=manifest['software']['git']['commit'],
                                  exact_render=True, steps_recorded=134, steps_executed=134,
                                  trace_within_tolerance=True, reset_violations={},
                                  state_writes_after_action_start=0, replay_task_success=True,
                                  source_first_success_step=133, replay_first_success_step=133)))
"""
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            args = SimpleNamespace(episode=self.root, report=work / "report.json", bundle=work / "bundle.zip",
                                   cache=work / "cache", allow_dirty_source=True, toolchain=None,
                                   overlay=None, lab=work / "lab")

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
