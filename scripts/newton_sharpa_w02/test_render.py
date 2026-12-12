"""CPU tests for the input, material, camera and output contracts."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh
import zarr

from appearance import checked, parts, w02_sources
from prepare_visuals import prepare, prepared_sources
from recording import SIDES, digest, hand_links, read_episode, validate
from render_episode import arguments


def example():
    labels = ["/World/DexJoCoRobots/Arm/" + link for side in SIDES
              for link in hand_links(side) + [side + "_wrist_fisheye_mount"]]
    visual = dict(field="newton_visual_body_pose", pose_layout="world_xyz_quaternion_xyzw",
                  frame_alignment="state_before_action", body_labels=labels[::-1])
    joints = {s: [f"joint{i}_{s}_1" for i in range(1, 8)] +
                 [f"{s[0]}_sharpa_{i}" for i in range(20)] for s in SIDES}
    meta = dict(arm_type="rokae", hand_type="sharpa", sim_backend="isaacsim_newton", data_fps=30, step_count=2)
    return meta, dict(recorded_visual_state=visual, robot_sides=list(SIDES), robot_joint_names=joints,
                      control_dt=1 / 30, physics_config={"solver": {"solver": "SolverSteel"}})


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.meta, self.newton = example()
        self.visual = self.newton["recorded_visual_state"]

    def test_missing_and_duplicate_links(self):
        labels = self.visual["body_labels"]
        name = labels.pop()
        with self.assertRaisesRegex(ValueError, "right_palm_link"):
            validate(self.meta, self.newton)
        labels.extend([name, name])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(self.meta, self.newton)

    def test_isaac_lab_link_paths(self):
        labels = self.visual["body_labels"]
        expected = validate(self.meta, self.newton)
        labels[:] = [p.replace("/DexJoCoRobots/", "/envs/env_0/" +
                               ("RightRobot/" if "/right_" in p else "LeftRobot/")) for p in labels]
        self.assertEqual(validate(self.meta, self.newton), expected)
        labels[0] = labels[0].replace("env_0", "env_1")
        with self.assertRaisesRegex(ValueError, "Missing"):
            validate(self.meta, self.newton)

    def test_wrong_joint_order(self):
        joints = self.newton["robot_joint_names"]["left"]
        joints[:2] = reversed(joints[:2])
        with self.assertRaisesRegex(ValueError, "ROKAE joint order"):
            validate(self.meta, self.newton)

    def test_incompatible_sources(self):
        for node, key, value in [
            (self.meta, "hand_type", "wuji2"), (self.meta, "data_fps", 60),
            (self.newton, "control_dt", 1 / 60), (self.newton, "robot_sides", ["left", "right"]),
            (self.newton["physics_config"]["solver"], "solver", "other"),
            (self.visual, "frame_alignment", "state_after_action"),
            (self.visual, "pose_layout", "world_xyz_quaternion_wxyz"),
        ]:
            with self.subTest(key=key), patch.dict(node, {key: value}), self.assertRaises(ValueError):
                validate(self.meta, self.newton)

    def test_zip_pose_order_and_source_immutability(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "collection_meta.json").write_text(json.dumps(self.meta))
            schema = {"environment_schema": {"newton": self.newton}}
            (root / "recording_schema.json").write_text(json.dumps(schema))
            archive = root / "replay.zarr.zip"
            pose = np.zeros((2, 44, 7))
            pose[:, :, -1] = 1
            pose[1, :, 0] = np.arange(44)
            robot = np.arange(108).reshape(2, 2, 27)
            for invalid in (False, True):
                if invalid:
                    pose[0, 0, -1] = 0
                with zarr.storage.ZipStore(str(archive), mode="w") as store:
                    group = zarr.group(store=store).create_group("data")
                    group.array("newton_visual_body_pose", pose)
                    group.array("newton_robot_joint_position", robot)
                    group.array("state", np.ones((2, 4)))
                before = digest(archive)
                if invalid:
                    with self.assertRaisesRegex(ValueError, "quaternions"):
                        read_episode(root)
                else:
                    _, states, arms, links = read_episode(root)
                    self.assertEqual(states.shape, (2, 4))
                    np.testing.assert_array_equal(arms[1], robot[1, :, :7].ravel())
                    self.assertEqual(links["right_palm_link"][1, 0], 43)
                self.assertEqual(digest(archive), before)

    def test_source_output_guard(self):
        args = ["render_episode", "--runtime", "rt", "--xml-dir", "xmls", "--episode", "raw"]
        with patch("sys.argv", args + ["--output", "raw/videos"]), patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                arguments()

    def test_bad_asset_hash(self):
        with self.assertRaisesRegex(ValueError, "Unexpected visual asset"):
            checked(Path(__file__), "0" * 64)

    def test_mirrored_contact_pads_preserve_surface(self):
        mesh = trimesh.creation.box(extents=[.03, .013, .014])
        mesh.apply_translation([.015, 0, 0])
        for side, sign in (("left", -1), ("right", 1)):
            split = dict(parts(mesh, side + "_index_PP"))
            self.assertAlmostEqual(mesh.area, sum(m.area for m in split.values()))
            self.assertTrue(np.all(split["Grip"].triangles_center[:, 2] * sign > .0024))
            self.assertIn("Alloy", split)

    @unittest.skipUnless(os.environ.get("W02_XML_DIR"), "requires collection meshes")
    def test_vendor_visuals_match_collection(self):
        xml = Path(os.environ["W02_XML_DIR"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "prepared"
            prepare(xml / "sharpa_w02/meshes/right", out)

            def signature(items):
                return [(link, path.name, digest(path), g.get("pos"), g.get("quat"), g.get("rgba"))
                        for link, g, path in items]

            self.assertEqual(signature(prepared_sources(out)), signature(w02_sources(xml)))
            next(out.glob("*.STL")).write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Unexpected W02"):
                list(prepared_sources(out))

    @unittest.skipUnless(os.environ.get("W02_XML_DIR"), "requires collection meshes")
    def test_collection_mesh_coverage(self):
        assets = list(w02_sources(Path(os.environ["W02_XML_DIR"])))
        self.assertEqual(len(assets), 54)
        self.assertEqual({name for name, _, _ in assets}, {k for s in SIDES for k in hand_links(s)})
        for _, _, file in assets:
            mesh = trimesh.load_mesh(file)
            split = list(parts(mesh, file.stem))
            self.assertEqual(sum(len(m.faces) for _, m in split), len(mesh.faces), file.name)


class CameraTest(unittest.TestCase):
    def test_official_camera_contract(self):
        import sys
        from official import task_name

        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "handson"), *sys.path]):
            from handson.evaluation.camera_contracts import select
            from handson.tasks.registry import TASKS
            tasks = [name for name in TASKS if name.startswith("t")]
            self.assertEqual(len(tasks), 50)
            for name in tasks:
                self.assertEqual(task_name(TASKS[name].checkpoint_name), name)
                for backend in ("physx", "newton"):
                    spec = select(name, physics_backend=backend)[0]["cameras"]
                    self.assertEqual(spec["main"]["image_hwc"], [480, 854, 3])
                    for side in SIDES:
                        self.assertEqual(spec["wrist_" + side]["image_hwc"], [480, 848, 3])

    def test_video_validation(self):
        import av
        from render_episode import check_video

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tiny.mp4"
            shape = (48, 64, 3)
            with av.open(str(path), "w") as output:
                stream = output.add_stream("h264", rate=30)
                stream.height, stream.width, _ = shape
                for i in range(3):
                    frame = av.VideoFrame.from_ndarray(np.full(shape, 50 * i, np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
            check_video(path, 3, shape)
            with self.assertRaisesRegex(RuntimeError, "Expected 4 frames"):
                check_video(path, 4, shape)
            with self.assertRaisesRegex(RuntimeError, "format"):
                check_video(path, 3, (64, 48, 3))


if __name__ == "__main__":
    unittest.main()
