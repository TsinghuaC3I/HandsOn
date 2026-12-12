"""CPU checks for the shared visual replay contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from render import write_camera_info
from objects import Objects, resolve, xyzw
from trajectory import wuji_poses
from unittest.mock import patch


class SharedReplayTests(unittest.TestCase):
    def test_quaternion_conventions(self):
        row = np.array([1., 2., 3., 1., 0., 0., 0.])
        np.testing.assert_array_equal(xyzw(row), [1, 2, 3, 0, 0, 0, 1])
        np.testing.assert_array_equal(xyzw(row, scalar_first=False), row)
        with self.assertRaises(ValueError):
            xyzw(np.zeros(7))

    def test_imported_name_and_ambiguity(self):
        first = SimpleNamespace(count=1, prim_paths=["/World/A/bowl"])
        other = SimpleNamespace(count=1, prim_paths=["/World/B/bowl"])
        self.assertIs(resolve("/World/Task/Geometry/tn__024_bowl_", {"024_bowl": first}), first)
        with self.assertRaises(ValueError):
            resolve("/World/Task/bowl", {"a": first, "b": other})

    def test_table_test_uses_actual_pose(self):
        obj = Objects.__new__(Objects)
        obj.table_bounds = np.array([[-.4, -.8, -.03], [.4, .8, .03]])
        obj.table_pose = np.array([-.15, 0., .912, 0., 0., 0., 1.])
        camera = np.eye(4)
        camera[:3, 3] = [-.406, .269, .931]
        self.assertIsNotNone(obj.table_occlusion(camera))
        camera[2, 3] = .945
        self.assertIsNone(obj.table_occlusion(camera))
        obj.table_bounds = None
        self.assertIsNone(obj.table_occlusion(camera))

    def test_kinematics_by_name(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            xml = root / "source/dexjoco/dexjoco/sim/envs/xmls/rokae_wuji2_right.xml"
            xml.parent.mkdir(parents=True)
            xml.write_text('<mujoco><worldbody><body name="base" pos="1 0 0">'
                           '<joint name="joint1_right" axis="0 0 1"/>'
                           '<body name="palm" pos="1 0 0"/></body></worldbody></mujoco>')
            args = root, "right", ["joint1_right_1"], np.array([[0.], [np.pi / 2]])
            with self.assertRaises(ValueError):
                wuji_poses(*args)
            with patch("trajectory.digest", return_value="fixture"), patch.dict(
                    "trajectory.ARM_XML", {"right": "fixture"}):
                poses = wuji_poses(*args)
            np.testing.assert_allclose(poses["palm"][:, :3], [[2, 0, 0], [1, 1, 0]])

    def test_video_intrinsics_match_camera_contract(self):
        path = Path(__file__).resolve().parents[2] / "handson/handson/evaluation/camera_contract.json"
        contract = json.loads(path.read_text())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_camera_info(root, contract)
            info = json.loads((root / "camera_info.json").read_text())["camera_info"]
            for role, spec in contract["cameras"].items():
                for field in ("K_effective", "D_effective", "projection", "image_hwc"):
                    self.assertEqual(info[role][field], spec[field])
                self.assertEqual(info[role]["video_file"], role + ".mp4")


if __name__ == "__main__":
    unittest.main()
