"""CPU regressions for public physical replay preparation and validation."""
import json
import hashlib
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


def write_reset_source(root, body):
    path = root / "dexjoco/dexjoco/sim/isaaclab/bimanual_assembly_env.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("class BimanualAssemblyIsaacLabEnv:\n    def reset(self, seed=None):\n"
                    + "\n".join("        " + line for line in body.splitlines()) + "\n")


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
        self._check_staged_replay(warp_sm89=False)

    def test_sm89_configures_warp_in_the_driver_process(self):
        self._check_staged_replay(warp_sm89=True)

    def _check_staged_replay(self, *, warp_sm89):
        sha = next(sha for sha, tasks in physics_runtime.SUPPORTED_REVISIONS.items() if self.meta["task_name"] in tasks)
        self.manifest["software"]["git"]["commit"] = sha
        self.manifest["software"]["git"]["dirty"] = True
        self.manifest["environment"] = {"variables": {"DEXJOCO_BACKGROUND_MODE": "off"}}
        self.manifest["recording"].update(source_scene_generation=8, episode_reset_ordinal=7,
                                          source_scene_rebuild_per_reset=True)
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
assert sys.argv[2] == '--report' and sys.argv[4:9] == ['--extend-steps', '0', '--prior-resets', '1', '--render-dir']
assert (stage / 'replay.zarr/data/succeed/.zarray').is_file()
assert manifest['recording']['target_label'] == 'pear'
assert os.environ['DEXJOCO_BACKGROUND_MODE'] == 'off'
cache = Path(os.environ['DEXJOCO_ISAACLAB_CACHE'])
assert cache.parent == stage.parent and cache.name == 'scene-cache'
views = ('main', 'wrist_left', 'wrist_right')
for key in views:
    (Path(sys.argv[9]) / (key + '.mp4')).write_bytes(b'test')
report.write_text(json.dumps(dict(passed=True, replay_commit=manifest['software']['git']['commit'],
                                  exact_render=True, steps_recorded=134, steps_executed=134,
                                  trace_within_tolerance=True, reset_violations={},
                                  state_writes_after_action_start=0, replay_task_success=True,
                                  source_first_success_step=133, replay_first_success_step=133,
                                  videos={'frames': dict.fromkeys(views, 134)})))
"""
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            snapshot = work / "cache" / "bundle-digest" / sha
            snapshot.mkdir(parents=True)
            driver = snapshot / "scripts" / "physics_replay.py"
            driver.parent.mkdir()
            if warp_sm89:
                (driver.parent / "warp.py").write_text("from types import SimpleNamespace\nconfig = SimpleNamespace()\n")
                child = ("import warp\nassert warp.config.cuda_output == 'ptx'\n"
                         "assert warp.config.ptx_target_arch == 89\n") + child
            driver.write_text(child)
            driver.chmod(0o555)
            write_reset_source(snapshot, "if self._launch_isaac and self._newton_initial_reset_complete:\n"
                                         "    self.hard_reset_scene(seed=seed)")
            args = SimpleNamespace(episode=self.root, report=work / "report.json", bundle=work / "bundle.zip",
                                   cache=work / "cache", allow_dirty_source=True, toolchain=None,
                                   overlay=None, lab=work / "lab", render_dir=work / "videos", render=False,
                                   warp_sm89=warp_sm89)

            def run_child(source, argv, **kwargs):
                self.assertTrue(source.is_relative_to(args.cache))
                self.assertFalse((source / "scripts/physics_replay.py").samefile(driver))
                staged_driver = Path(argv[1] if warp_sm89 else argv[0])
                self.assertEqual(staged_driver, source / "scripts/physics_replay.py")
                self.assertEqual(staged_driver.stat().st_mode & 0o777, 0o755)
                self.assertEqual(kwargs["lab"], args.lab)
                return [sys.executable, *argv], os.environ.copy()

            with patch("physics_runtime.materialize", return_value=snapshot), patch("physics_toolchain.command", run_child):
                self.assertEqual(replay.run(args), 0)
            report = json.loads(args.report.read_bytes())
            self.assertEqual(report.get("requested_warp_ptx_target_arch"), 89 if warp_sm89 else None)
            self.assertEqual(report["recorded_target_label"], "pear")
            self.assertEqual(report["environment_schema_version"], 3)
            self.assertEqual(report["runtime_bundle_sha256"], physics_runtime.PIN.read_text().split()[0])
            self.assertEqual(report["episode_id"], "fruit-demo")
            self.assertEqual(report["prior_resets_requested"], 1)
            self.assertEqual(report["collector_scene_reset_behavior"], "rebuild_after_first_reset")
            self.assertEqual(report["source_episode_reset_ordinal"], 7)
            self.assertTrue(report["videos_complete"])
            self.assertEqual(report["verification_mode"], "clean_commit_comparison_for_modified_recording")
            self.assertFalse(report["certification_eligible"])
        self.assertFalse((self.root / "replay.zarr").exists())

    def test_scene_warmup_follows_recorded_scene_generation(self):
        for rebuild, generation, ordinal, expected in (
                (True, 0, 0, 0), (True, 0, 110, 0), (False, 0, 8, 0),
                (True, 1, 0, 1), (True, 44, 44, 1), (None, None, None, 0)):
            with self.subTest(rebuild=rebuild, generation=generation, ordinal=ordinal):
                self.assertEqual(replay.prior_resets_for({
                    "source_scene_rebuild_per_reset": rebuild, "source_scene_generation": generation,
                    "episode_reset_ordinal": ordinal}, "rebuild_after_first_reset"), expected)

    def test_prior_resets_follow_the_collector_reset_implementation(self):
        recording = {"source_scene_rebuild_per_reset": True, "source_scene_generation": 29}
        guard = 'self._physics_backend == "newton" and self._launch_isaac and not self._manual_reset_already_applied'
        for condition, expected, prior_resets in (
                (guard, "rebuild_on_first_reset", 0),
                (guard + " and not skip_newton_scene_rebuild", "rebuild_on_first_reset", 0),
                (guard + " and not skip_newton_scene_rebuild and self._newton_initial_reset_complete",
                 "rebuild_after_first_reset", 1),
                (None, "no_scene_rebuild", 0)):
            with self.subTest(condition=condition):
                body = ("if " + condition + ":\n    self.hard_reset_scene(seed=seed)" if condition else "pass")
                write_reset_source(self.root, body)
                behavior = replay.scene_reset_behavior(self.root)
                self.assertEqual(behavior, expected)
                self.assertEqual(replay.prior_resets_for(recording, behavior), prior_resets)

    def test_bc011_alternating_pen_uses_recorded_scene_generation(self):
        # The first reset for all published BC011 collectors keeps the initial
        # scene. Each subsequent hard reset selects the other model.
        for initial in (0, 1):
            for generation in (0, 1, 2, 3, 41, 42):
                recording = {"randomize": True, "source_scene_rebuild_per_reset": True,
                             "source_scene_generation": generation}
                warm = replay.prior_resets_for(recording, "rebuild_after_first_reset", alternating_pen=True)
                self.assertEqual((initial + warm) % 2, (initial + generation) % 2)
                self.assertEqual(warm > 0, generation > 0)
                self.assertLessEqual(warm, 2)
                self.assertEqual(replay.prior_resets_for(recording, "rebuild_after_first_reset"),
                                 int(generation > 0))
        with self.assertRaisesRegex(ValueError, "rebuild history"):
            replay.prior_resets_for({"randomize": True}, "no_scene_rebuild", alternating_pen=True)

    def test_bc011_confirms_actual_runtime_pen_against_recorded_model(self):
        import runpy

        variants = ["black/pen.usda", "silver/pen.usda"]

        def schema(index):
            return {"reset_replay_contract": {"bc011_pen_variant": variants[index],
                    "bc011_pen_variant_index": index, "bc011_pen_variants": variants}}

        # Some published drivers validate robot state, others have no validator.
        # Both read the native schema immediately after the final seeded reset.
        for validator in ("", "        validate(recorded, runtime_schema)\n"):
            driver = self.root / "physics_replay.py"
            original = ("def replay(raw_env, environment_schema, report, validate):\n"
                        "    if True:\n        recorded = environment_schema\n"
                        "        runtime_schema = raw_env.get_recording_schema() or {}\n"
                        + validator + "        report['stepped'] = True\n")
            driver.write_text(original)
            run = runpy.run_path(str(replay.bc011_replay_driver(driver)))["replay"]
            self.assertEqual(driver.read_text(), original)
            for index in (0, 1):
                for live in (0, 1):
                    with self.subTest(validator=bool(validator), index=index, live=live):
                        report = {}
                        env = SimpleNamespace(get_recording_schema=lambda: schema(live))
                        if index == live:
                            run(env, schema(index), report, lambda source, runtime: None)
                            self.assertTrue(report['stepped'])
                        else:
                            with self.assertRaisesRegex(ValueError, "different pen"):
                                run(env, schema(index), report, lambda source, runtime: None)
                            self.assertNotIn('stepped', report)
                        self.assertEqual(report["replay_pen"], {"asset": variants[live], "index": live})
        contract = schema(0)["reset_replay_contract"]
        for changes in ({"bc011_pen_variant_index": True}, {"bc011_pen_variant": variants[1]},
                        {"bc011_pen_variants": ["same", "same"]}):
            with self.assertRaisesRegex(ValueError, "Invalid BC011"):
                replay.bc011_pen(dict(contract, **changes))

    def test_lw_origin_uses_the_live_settled_observation_before_action_zero(self):
        driver = self.root / "physics_replay.py"
        source = ("def run(env, recording, report):\n"
                  "    if env is not None:\n"
                  "        observation, _info = env.reset(**_episode_reset_kwargs(recording))\n"
                  "        return observation\n")
        driver.write_text(source)
        adapted = replay.lw_replay_driver(driver)
        self.assertEqual(driver.read_text(), source)
        reset_info = {"seed": 17}
        env = SimpleNamespace(reset=lambda **kwargs: ("before settling", kwargs))
        origin = {"task_recording_origin_acceptance": {"accepted": True}, "physics_steps": 77,
                  "stable_steps_required": 75, "stable_steps_observed": 75,
                  "final_boundary_task_and_joint_velocity_exact_zero": True}

        def stabilize(actual_env, observation, info):
            self.assertIs(actual_env, env)
            self.assertEqual((observation, info), ("before settling", reset_info))
            return "settled observation", {"physical_recording_origin": origin}

        scope = {"_episode_reset_kwargs": lambda recording: reset_info}
        exec(compile(adapted.read_text(), str(adapted), "exec"), scope)
        module = SimpleNamespace(stabilize_recording_origin=stabilize)
        with patch.dict(sys.modules, {"dexjoco.sim.isaaclab.recording_origin": module}):
            report = {}
            self.assertEqual(scope["run"](env, {}, report), "settled observation")
            self.assertEqual(report["native_stable_recording_origin"]["physics_steps"], 77)
            origin["task_recording_origin_acceptance"]["accepted"] = False
            with self.assertRaisesRegex(ValueError, "did not accept"):
                scope["run"](env, {}, {})

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_laptop_replays_operator_commands_before_recorded_drives(self):
        import numpy as np

        original = self.root / "physics_replay.py"
        source = ("def run(recording, data, raw_env, report):\n"
                  "    if data is not None:\n"
                  "        step_count = report['steps_recorded']\n"
                  "        for index in range(step_count):\n"
                  "            raw_env.drive(index)\n")
        original.write_text(source)
        adapted = replay.fu015_replay_driver(original)
        self.assertEqual(original.read_text(), source)
        scope = {"np": np}
        exec(compile(adapted.read_text(), str(adapted), "exec"), scope)
        actions = np.arange(108, dtype=float).reshape(2, 54)
        calls = []
        raw_env = SimpleNamespace(_apply_action=lambda a: calls.append((a["right"].tolist(), a["left"].tolist())),
                                  drive=lambda i: calls.append(i))
        recording = {"action_storage_layout": "right_pose_hand_then_left_pose_hand"}
        report = {"steps_recorded": 2}
        scope["run"](recording, {"action": actions}, raw_env, report)
        self.assertEqual(calls, [(list(range(27)), list(range(27, 54))), 0,
                                 (list(range(54, 81)), list(range(81, 108))), 1])
        self.assertEqual(report["task_operator_input"], "recorded_action_for_native_hinge_controller")
        for layout, invalid in [({}, actions), (recording, actions[:, :53]), (recording, actions * np.nan)]:
            with self.assertRaisesRegex(ValueError, "FU015"):
                scope["run"](layout, {"action": invalid}, raw_env, report)

    def test_archived_pbr_maps_are_visible_to_collector_suffix_lookup(self):
        input_dir = self.root / "replay_assets/table_material"
        input_dir.mkdir(parents=True)
        layer = input_dir / "material.usda"
        layer.write_text("layer")
        hashes = {}
        for role in ("Color", "NormalGL", "Roughness", "Metalness"):
            data = role.encode()
            digest = hashlib.sha256(data).hexdigest()
            filename = digest[:12] + "_Metal01_2K-JPG_" + role + ".jpg"
            (input_dir / filename).write_bytes(data)
            hashes[filename] = digest
        appearance = {"layer": "replay_assets/table_material/material.usda",
                      "sha256": hashlib.sha256(layer.read_bytes()).hexdigest(), "textures": hashes}
        stage = self.root / "stage"
        replay.stage_table_appearance(self.root, stage, {"assets": {"table_appearance": appearance}})
        for name in hashes:
            actual = stage / "replay_assets/table_material" / name
            self.assertTrue(actual.samefile(actual.with_name(name.split("_", 1)[1])))
            self.assertFalse((input_dir / name.split("_", 1)[1]).exists())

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
    return Path("archived-color.jpg"), Path("0123456789ab_archived-color.jpg")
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
    os.environ["DEXJOCO_NEWTON_REPLAY_PROFILE"] = str(
        newton_schema["determinism"]["profile"]
    )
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
            result = (
                run_newton_drive_control_step(
                    raw_env, trace, schema, drive_path.control_step(after)
                )
            )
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
        with patch.dict(os.environ, {}, clear=True):
            adapter._apply_replay_profile({"determinism": {}})
            self.assertNotIn("DEXJOCO_NEWTON_REPLAY_PROFILE", os.environ)
            adapter._apply_replay_profile({"determinism": {"profile": "local_debug_v1"}})
            self.assertEqual(os.environ["DEXJOCO_NEWTON_REPLAY_PROFILE"], "local_debug_v1")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_as019_combines_live_contact_controller_and_recorded_drives(self):
        from types import SimpleNamespace
        import numpy as np

        events = []
        class Scene:
            _hand_action_dim = 20
            def _as019_pre_substep(self, index, count):
                events.append(("force", index, count))
            def _apply_action(self, commands):
                events.append(("action", commands["right"][0], commands["left"][0]))
        scene = Scene()
        scene._dexjoco_pre_physics_substep_callback = scene._as019_pre_substep
        class Trace:
            def apply_robot_joint_targets(self, target, schema):
                events.append(("target", target))
                return 1
        def native(env, trace, schema, drive):
            self.assertIsNone(env._dexjoco_pre_physics_substep_callback)
            for i in range(drive.substep_count):
                self.assertEqual(trace.apply_robot_joint_targets(i + 2, schema), 1)
            raise RuntimeError("simulator stopped")
        args = (native, scene, Trace(), {}, SimpleNamespace(substep_count=2),
                np.arange(54), "right_pose_hand_then_left_pose_hand")
        with self.assertRaisesRegex(RuntimeError, "simulator stopped"):
            adapter._as019_control_step(*args)
        self.assertEqual(events, [("action", 0, 27), ("force", 0, 2), ("target", 2),
                                  ("force", 1, 2), ("target", 3)])
        self.assertEqual(scene._dexjoco_pre_physics_substep_callback, scene._as019_pre_substep)
        scene._dexjoco_pre_physics_substep_callback = lambda *_: None
        with self.assertRaisesRegex(RuntimeError, "original"):
            adapter._as019_control_step(*args)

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
