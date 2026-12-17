"""Regression coverage for archived face-varying data on the imported T31 coffee machine."""
import unittest
from importlib.util import find_spec

import numpy as np

from handson.sim.isaaclab import t31_coffee_visual as coffee


class CoffeeVisualTest(unittest.TestCase):
    def test_original_order_and_vertex_sharing(self):
        src = coffee._source_mesh()
        corners = np.arange(len(src[1])).reshape(-1, 3)[::-1, [1, 2, 0]].ravel()
        vertex_order = np.arange(len(src[0]))[::-1]
        imported = (src[0][vertex_order], (len(vertex_order) - 1 - src[1][corners]).astype(np.int32),
                    src[2][corners], src[3][corners])
        coffee._verify_permutation(src, imported)
        with self.assertRaisesRegex(ValueError, "winding"):
            coffee._verify_permutation(src, (imported[0], imported[1], imported[2], src[3]))
        backwards = np.arange(len(src[1]))
        backwards[[0, 1]] = [1, 0]
        with self.assertRaisesRegex(ValueError, "winding"):
            coffee._verify_permutation(src, (src[0], src[1][backwards], src[2][backwards], src[3][backwards]))

    def test_duplicate_faces_and_coincident_seams(self):
        points = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,0], [-1,0,0]], dtype=np.float32)
        index = np.array([0,1,2, 3,2,4, 0,4,1, 0,1,2], dtype=np.int32)
        normal = np.zeros((len(index),3), dtype=np.float32)
        uv = np.zeros((len(index),2), dtype=np.float32)
        source = (points, index, normal, uv)
        coffee._verify_permutation(source, source)
        changed = index.copy()
        changed[0] = 3
        with self.assertRaisesRegex(ValueError, "sharing"):
            coffee._verify_permutation(source, (points, changed, normal, uv))
        extra = index.copy()
        extra[-3:] = index[3:6]
        with self.assertRaisesRegex(ValueError, "multiplicity"):
            coffee._verify_permutation(source, (points, extra, normal, uv))

    @unittest.skipUnless(find_spec("pxr"), "OpenUSD is required for the session-layer check")
    def test_alignment_is_visual_and_session_local(self):
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt

        src = coffee._source_mesh()
        order = np.arange(len(src[1])).reshape(-1, 3)[::-1].ravel()
        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, coffee.VISUAL_PATH)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(src[0]))
        mesh.CreateFaceVertexCountsAttr([3] * (len(order) // 3))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(src[1][order]))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(src[2][order]))
        mesh.SetNormalsInterpolation("faceVarying")
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        uv.Set(Vt.Vec2fArray.FromNumpy(src[3][order]))
        archive = UsdGeom.Mesh.Define(stage, "/Archive")
        archive.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(src[2]))
        archive.SetNormalsInterpolation("faceVarying")
        archived_uv = UsdGeom.PrimvarsAPI(archive).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        archived_uv.Set(Vt.Vec2fArray.FromNumpy(src[3]))
        collider = UsdGeom.Mesh.Define(stage, "/World/Task/collision")
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        original_layer = stage.GetRootLayer().ExportToString()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            coffee.align_archived_surface(archive.GetPrim(), mesh.GetPrim())
            np.testing.assert_array_equal(mesh.GetFaceVertexIndicesAttr().Get(), src[1])
            with self.assertRaisesRegex(ValueError, "visual or material subsets"):
                coffee.align_archived_surface(archive.GetPrim(), collider.GetPrim())
        self.assertEqual(stage.GetRootLayer().ExportToString(), original_layer)
        self.assertFalse(stage.GetSessionLayer().GetPrimAtPath(collider.GetPath()))


if __name__ == "__main__":
    unittest.main()
