"""Visual geometry only. All W02 transforms come from pre-action world poses."""
import json
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from details import arm_details, joint_covers
from prepare_visuals import prepared_sources
from recording import SIDES, digest, hand_links

ROOT = "/World/SharpaW02"
XML_SHA = {
    "left": "66ec6f68e41df88be4ce1df34993d6b092b8b497fbfd3ca4bf4f1902439c79fb",
    "right": "ee1d4964d99447170a4ececcd9e1bff487e7e667ae68eeb83fd55cd125aaf286",
}
SOURCE_SHA = "6c962683ac4789f33d7972256590941a9e33228fa3030648c3aa0e0568e395bf"
ARM_SHA = "4060eafd007910b04b9a389c0e5973f7c2b299cde57ce64bf105fe1344d9bf05"
# Linear base colour, metalness, perceptual roughness. Keep V16 exposure fixed.
FINISH = {
    "Porcelain": ((.68, .716, .732), .02, .35),
    "Bearing": ((.44, .465, .48), .86, .34),
    "Alloy": ((.656, .699, .742), .78, .30),
    "Hinge": ((.49, .52, .55), .94, .205),
    "Grip": ((.225, .247, .268), .015, .68),
    "Tip": ((.22, .235, .252), .02, .605),
    "Gasket": ((.016, .019, .022), .05, .53),
    "Indicator": ((.012, .41, .67), .08, .29),
}


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected visual asset {path}")
    return path


def w02_sources(folder):
    model = folder / "sharpa_w02"
    hashes = json.loads(checked(model / "source.json", SOURCE_SHA).read_text())["mesh_sha256"]
    for side in SIDES:
        src = ElementTree.parse(checked(folder / f"rokae_sharpa_{side}.xml", XML_SHA[side]))
        meshes = {item.get("name"): folder / item.get("file") for item in src.findall(".//asset/mesh")}
        found = set()
        for body in src.findall(".//body"):
            link = body.get("name")
            if link not in hand_links(side):
                continue
            for g in body.findall("geom"):
                if (g.get("contype"), g.get("conaffinity")) != ("0", "0"):
                    continue
                file = meshes[g.get("mesh")]
                key = str(file.relative_to(model / "meshes"))
                found.add(key)
                yield link, g, checked(file, hashes[key])
        if found != {k for k in hashes if k.startswith(side + "/")}:
            raise ValueError(f"Incomplete {side} W02 mesh coverage")


def material(stage, name, props):
    from pxr import UsdShade, Sdf
    path = f"{ROOT}/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    color, metal, rough = props
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if name == "Indicator":
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set((.01, .28, .45))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def parts(mesh, stem):
    """Keep complete connected CAD inserts together, including mirrored links."""
    masks = {}
    for indices in trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces))):
        pts = mesh.vertices[mesh.faces[indices].reshape(-1)] * 1000
        lo, hi = pts.min(0), pts.max(0)
        finish = "Alloy"
        if "hand_C_MC" in stem:
            if lo[0] > 9:
                finish = "Grip"
        elif "_TIP" in stem:
            finish = "Tip" if hi[0] > 4 else "Alloy"
        elif "_VL" in stem or hi[0] < 14:
            finish = "Hinge"
        elif stem.endswith(("_PP", "_MP")):
            # The CAD shells overlap internally. Assign the insert on the
            # palmar side only, keeping its machined rim and dorsal shell.
            axis = 2 if stem.endswith("_PP") else 1
            sign = -1 if axis == 2 and stem.startswith("left") else 1
            centres = mesh.triangles_center[indices] * 1000
            depth = sign * centres[:, axis]
            pad = (depth > 2.4) & (centres[:, 0] > 4.)
            if np.any(pad):
                masks.setdefault("Grip", []).extend(np.asarray(indices)[pad])
                indices = np.asarray(indices)[~pad]
        if len(indices):
            masks.setdefault(finish, []).extend(indices)
    for finish, ids in masks.items():
        yield finish, mesh.submesh([np.sort(ids)], append=True, repair=False)


def put_mesh(stage, path, mesh, mat):
    from pxr import UsdGeom, UsdShade, Vt
    # Welded STL normals across tangent triangles, creases at machined edges.
    smooth = trimesh.graph.smooth_shade(mesh, angle=np.radians(38))
    geo = UsdGeom.Mesh.Define(stage, path)
    geo.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(smooth.vertices, np.float32)))
    geo.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(smooth.faces, np.int32).ravel()))
    geo.CreateFaceVertexCountsAttr(Vt.IntArray(len(smooth.faces), 3))
    geo.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(smooth.vertex_normals, np.float32)))
    geo.SetNormalsInterpolation("vertex")
    geo.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(mat)


def dorsal_ring():
    # Fit the low-profile lens to the crown of the W02 back cover (millimetres).
    a = np.linspace(0, np.pi * 2, 64, endpoint=False)
    radii = np.array([6.9, 8.0])
    y, dz = np.outer(np.sin(a), radii).ravel(), np.outer(np.cos(a), radii).ravel()
    x = -21.72 + .057 * dz + .0019 * dz**2 - .002 * y**2
    vertices = np.column_stack((x, y, dz + 41)) * .001
    i = np.arange(0, len(vertices), 2)
    f = np.vstack([np.column_stack((i, i+1, i+2)), np.column_stack((i+1, i+3, i+2))])
    return trimesh.Trimesh(vertices, f % len(vertices), process=False)


def install(stage, a, roots=None):
    from pxr import UsdGeom, UsdPhysics, UsdShade, Usd, Sdf
    from dexjoco.sim.isaaclab.wuji2_appearance import _physics_signature, _physics_material_signature

    def fingerprint():
        return [_physics_signature(stage), _physics_material_signature(stage)]

    before = fingerprint()
    assets = list(w02_sources(a.xml_dir) if a.xml_dir else prepared_sources(a.mesh_dir))
    arm = json.loads(checked(a.robot_assets / "manifest.json", ARM_SHA).read_text())
    arm_links = {i["link_name"]: i for i in arm["links"]}
    wrist = a.runtime / "assets/wuji2_photo_glove_link_v14"
    adapters = {it["link_name"]: it for it in json.loads((wrist / "manifest.json").read_text())["links"]}
    mats = {k: material(stage, k, value) for k, value in FINISH.items()}
    ops = {}
    hidden = []
    for side in SIDES:
        path = roots[side] if roots else f"/World/DexJoCoRobots/{side.title()}Robot"
        root = stage.GetPrimAtPath(path)
        links = {p.GetName(): p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        arms = [f"link{i}_{side}" for i in range(8)]
        adapter = "attachment_" + side
        for name in [*arms, adapter, *hand_links(side)]:
            link = links[name]
            if a.reference and (name in arms or name == adapter):
                continue
            for group in ("visuals", "ReferenceAppearance"):
                p = link.GetChild(group)
                if not p:
                    continue
                # Native HandsOn routes its live cable beside the palm mesh.
                # Keep the cable parent active when replacing the hand.
                if p.GetChild("RoutedWristLead"):
                    p = p.GetChild("BlenderVisuals")
                if any(any("Physics" in x or "Physx" in x for x in d.GetAppliedSchemas())
                       for d in Usd.PrimRange(p, Usd.TraverseInstanceProxies())):
                    raise RuntimeError("Refusing to retire a physical prim: " + str(p.GetPath()))
                hidden.append(str(p.GetPath()))
                p.SetActive(False)
            if name not in arms and name != adapter:
                continue
            item = adapters[name] if name == adapter else arm_links[name]
            base = wrist if name == adapter else a.robot_assets
            asset = checked(base / item["asset"], item["sha256"])
            child = "wrist_fisheye_flange_assembly_visual" if name == adapter else "visualW02"
            visual = UsdGeom.Xform.Define(stage, link.GetPath().AppendChild(child))
            visual.GetPrim().GetReferences().AddReference(Sdf.Reference(str(asset), item["prim"]))
            for p in Usd.PrimRange(visual.GetPrim()):
                if not p.IsA(UsdGeom.Mesh):
                    continue
                if name in arms:
                    finish = "Bearing" if "SpunAmber" in str(p.GetPath()) else "Porcelain"
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(mats[finish])
                elif p.GetName() == "RedCable":
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(mats["Gasket"])
            if name in arms:
                for detail, finish, mesh in arm_details(arms.index(name), side):
                    put_mesh(stage, str(visual.GetPath()) + "/" + detail, mesh, mats[finish])
        for name in hand_links(side):
            ops[name] = UsdGeom.Xform.Define(stage, ROOT + "/" + name).AddTransformOp()
            if not a.reference and name.endswith("_link2"):
                for detail, finish, mesh in joint_covers("finger1_" in name):
                    put_mesh(stage, f"{ROOT}/{name}/{detail}", mesh, mats[finish])
        if not a.reference:
            put_mesh(stage, f"{ROOT}/{side}_palm_link/StatusRing", dorsal_ring(), mats["Indicator"])
        for prim in Usd.PrimRange(root):
            if "/sites/" in str(prim.GetPath()) and prim.GetName().endswith("_tip"):
                if not prim.IsInstanceProxy() and prim.IsA(UsdGeom.Imageable):
                    UsdGeom.Imageable(prim).MakeInvisible()

    for name, g, asset in assets:
        mesh = trimesh.load_mesh(asset)
        pos = np.fromstring(g.get("pos", "0 0 0"), sep=" ")
        q = np.fromstring(g.get("quat", "1 0 0 0"), sep=" ")
        rot = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        if a.reference:
            color = tuple(map(float, g.get("rgba").split()[:3]))
            mats["MJCF"] = material(stage, asset.stem, (color, 0., .5))
        for finish, part in ([("MJCF", mesh)] if a.reference else parts(mesh, asset.stem)):
            part.vertices = part.vertices @ rot.T + pos
            put_mesh(stage, f"{ROOT}/{name}/{asset.stem}_{finish}", part, mats[finish])
    after = fingerprint()
    if after != before:
        raise RuntimeError(f"Physics or contact changed {before} -> {after}")
    audit = {"source_meshes": len(assets), "hand_frames": len(ops), "retired": hidden,
             "physics_and_contact_before": before, "physics_and_contact_after": after,
             "W02_source_sha256": SOURCE_SHA, "ROKAE_manifest_sha256": ARM_SHA}
    (a.output / "ROBOT.json").write_text(json.dumps(audit, indent=2))
    return ops


def apply_pose(ops, poses, index):
    from pxr import Gf
    for name, op in ops.items():
        p = poses[name][index].astype(float)
        mat = Gf.Matrix4d(1)
        mat.SetRotate(Gf.Quatd(p[6], Gf.Vec3d(*p[3:6])).GetNormalized())
        mat.SetTranslateOnly(Gf.Vec3d(*p[:3]))
        op.Set(mat)
