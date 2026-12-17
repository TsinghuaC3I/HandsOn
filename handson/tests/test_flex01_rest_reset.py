"""Unit tests for FLEX01 rest-node reset initialization and PhysX CUDA patches."""
import ast
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
YCB11_PATH = REPO_ROOT / "handson/handson/sim/isaaclab/ycb11_compress_sponge_env.py"
PATCH_DIR = REPO_ROOT / "scripts/patches"


class Flex01RestResetTests(unittest.TestCase):
    def test_current_volume_data_uses_rest_nodes_and_zero_velocity(self):
        # Extract _YCB11CurrentVolumeData without importing full IsaacLab bases
        # so the test passes on both sparse and full checkouts.
        source = YCB11_PATH.read_text()
        tree = ast.parse(source)
        cls_node = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "_YCB11CurrentVolumeData"
        )
        ns = {"Any": object, "np": np, "_tensor_numpy": lambda x: np.asarray(x)}
        exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(YCB11_PATH), "exec"), ns)
        VolumeData = ns["_YCB11CurrentVolumeData"]

        class _FakeTorch:
            @staticmethod
            def zeros_like(arr):
                return np.zeros_like(arr)

            @staticmethod
            def cat(items, dim=-1):
                return np.concatenate(items, axis=dim)

        rest = np.array([[[0.1, 0.2, 0.9], [0.2, 0.2, 0.9]]], dtype=np.float32)
        drifted = rest + np.array([[[0.0, 0.0, -0.0005], [0.0, 0.0, -0.0007]]], dtype=np.float32)
        drifted_vel = np.array([[[0.0, 0.0, -0.02], [0.0, 0.0, -0.03]]], dtype=np.float32)

        class _FakeView:
            def get_rest_nodal_positions(self):
                return rest

            def get_simulation_nodal_positions(self):
                return drifted

            def get_simulation_nodal_velocities(self):
                return drifted_vel

            def get_simulation_element_indices(self):
                return np.array([[[0, 1, 0, 1]]], dtype=np.int64)

        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            data = VolumeData(_FakeView())

        np.testing.assert_array_equal(data.default_nodal_state_w[:, :, :3], rest)
        np.testing.assert_array_equal(data.default_nodal_state_w[:, :, 3:], np.zeros_like(rest))
        np.testing.assert_array_equal(data._rest_nodes, rest.astype(np.float64))

    def test_physx_rigid_soft_determinism_patches_present(self):
        order_patch = PATCH_DIR / "physx-stable-rigid-soft-contact-order.patch"
        accum_patch = PATCH_DIR / "physx-serial-rigid-soft-accumulate.patch"
        self.assertTrue(order_patch.is_file(), order_patch)
        self.assertTrue(accum_patch.is_file(), accum_patch)
        order_text = order_patch.read_text()
        accum_text = accum_patch.read_text()
        self.assertIn("softbodyPrimitives.cu", order_text)
        self.assertIn("maxDiagnosticContacts = 4096", order_text)
        self.assertIn("softBody.cu", accum_text)
        self.assertIn("tNumContacts <= 4096u", accum_text)


if __name__ == "__main__":
    unittest.main()
