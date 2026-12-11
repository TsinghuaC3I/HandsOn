"""Align the original T31 coffee mesh with its archived per-corner shading."""
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

import numpy as np


VISUAL_PATH = "/World/Task/d09_coffee_machine/d09_coffee_machine/visuals/d09_coffee_machine_visual/d09_coffee_machine_visual"
_OBJ = Path(__file__).resolve().parents[1] / "envs/xmls/assets/t31_prepare_coffee/d09_coffee_machine_visual.obj"


@lru_cache(maxsize=1)
def _source_mesh():
    channels = {"v": [], "vt": [], "vn": []}
    corners = []
    for line in _OBJ.read_text().splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        kind, values = fields[0], fields[1:]
        if kind in channels:
            channels[kind].append([float(value) for value in values])
        elif kind == "f":
            if len(values) != 3:
                raise ValueError("T31 coffee visual requires triangles")
            for token in values:
                refs = [int(value) - 1 for value in token.split("/")]
                if len(refs) != 3 or min(refs) < 0:
                    raise ValueError("Unsupported T31 coffee OBJ corner")
                corners.append(refs)
        elif kind not in {"o", "s"}:
            raise ValueError(f"Unexpected T31 coffee OBJ directive {kind!r}")
    vertex, uv, normal = np.asarray(corners, dtype=np.int32).T
    return (np.asarray(channels["v"], dtype=np.float32), vertex.copy(),
            np.asarray(channels["vn"], dtype=np.float32)[normal],
            np.asarray(channels["vt"], dtype=np.float32)[uv])


def _oriented_faces(mesh):
    points, indices, normals, uv = mesh
    corners = np.concatenate((points[indices], normals, uv), axis=1).reshape(-1, 3, 8)
    for triangle in corners:
        rows = tuple(corner.tobytes() for corner in triangle)
        rotations = [b"".join(rows[start:] + rows[:start]) for start in range(3)]
        key = min(rotations)
        if rotations.count(key) != 1:
            raise ValueError("Ambiguous T31 coffee triangle")
        yield key, rotations.index(key)


def _verify_permutation(source, imported):
    """Prove that face and vertex renumbering preserves every corner and shared point."""
    if any(a.shape != b.shape or a.dtype != b.dtype for a, b in zip(source, imported)):
        raise ValueError("T31 coffee visual channel type or size changed")
    available = defaultdict(deque)
    for face, (key, rotation) in enumerate(_oriented_faces(imported)):
        available[key].append((face, rotation))
    imported_corners = []
    for key, rotation in _oriented_faces(source):
        if not available[key]:
            raise ValueError("T31 coffee face winding, corner attributes or multiplicity changed")
        face, imported_rotation = available[key].popleft()
        imported_corners.extend(3 * face + (i - rotation + imported_rotation) % 3 for i in range(3))
    source_points, source_indices = source[:2]
    imported_indices = imported[1][imported_corners]
    vertex_map = np.full(len(source_points), -1, dtype=np.int32)
    vertex_map[source_indices] = imported_indices
    if (np.any(vertex_map < 0) or len(np.unique(vertex_map)) != len(source_points)
            or not np.array_equal(vertex_map[source_indices], imported_indices)):
        raise ValueError("T31 coffee visual vertex sharing changed")


def align_archived_surface(src, dst):
    from pxr import Sdf, UsdGeom, UsdPhysics, Vt

    mesh = UsdGeom.Mesh(dst)
    if (not mesh or str(dst.GetPath()) != VISUAL_PATH or dst.HasAPI(UsdPhysics.CollisionAPI)
            or UsdGeom.Subset.GetAllGeomSubsets(mesh)):
        raise ValueError("Unexpected T31 coffee visual or material subsets")
    st = UsdGeom.PrimvarsAPI(dst).GetPrimvar("st")
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    if (not st or st.IsIndexed() or st.GetInterpolation() != "faceVarying"
            or mesh.GetNormalsInterpolation() != "faceVarying" or not np.all(counts == 3)):
        raise ValueError("Unexpected T31 coffee visual interpolation or topology")
    for primvar in UsdGeom.PrimvarsAPI(dst).GetPrimvarsWithValues():
        if primvar.GetPrimvarName() != "st" and primvar.GetInterpolation() != "constant":
            raise ValueError(f"Additional indexed T31 coffee channel {primvar.GetPrimvarName()}")
    source = _source_mesh()
    for name, aligned in zip(("normals", "primvars:st"), source[2:]):
        attr = src.GetAttribute(name)
        if (not attr or attr.GetMetadata("interpolation") != "faceVarying"
                or np.asarray(attr.Get()).tobytes() != aligned.tobytes()):
            raise ValueError(f"Archived T31 coffee {name} no longer matches the source OBJ")
    imported = tuple(np.asarray(attr.Get()) for attr in (
        mesh.GetPointsAttr(), mesh.GetFaceVertexIndicesAttr(), mesh.GetNormalsAttr(), st.GetAttr()))
    _verify_permutation(source, imported)
    # The surface loader will author the archived normals and UVs by face index.
    # Use that same source topology on just this session-layer visual.
    with Sdf.ChangeBlock():
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(source[0]))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(source[1]))
