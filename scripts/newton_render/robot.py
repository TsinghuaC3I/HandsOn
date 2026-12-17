"""Replace the template hand with the recorded embodiment, retaining the native arms."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

import appearance
from recording import SIDES, hand_links


def install_wuji(stage, args, roots):
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf
    from dexjoco.sim.isaaclab import wuji2_appearance as bundle
    from wuji2_cloth_bridges_v14 import JointCloth

    def fingerprint():
        return bundle._physics_signature(stage), bundle._physics_material_signature(stage)

    before = fingerprint()
    manifest, checksum = bundle._verified_manifest()
    items = {it["link_name"]: it for it in manifest["links"]}
    ops, hidden = {}, []
    for side in SIDES:
        root = stage.GetPrimAtPath(roots[side])
        links = {p.GetName(): p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        forearm = [f"link6_{side}", f"link7_{side}", "attachment_" + side]
        for name in [*forearm, *hand_links(side)]:
            for group in ("visuals", "ReferenceAppearance"):
                child = links[name].GetChild(group)
                if child and child.GetChild("RoutedWristLead"):
                    child = child.GetChild("BlenderVisuals")
                if child:
                    UsdGeom.Imageable(child).MakeInvisible()
                    hidden.append(str(child.GetPath()))
        for p in Usd.PrimRange(root):
            if "/sites/" in str(p.GetPath()) and p.GetName().endswith("_tip") and p.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(p).MakeInvisible()
        for name in [*forearm, side + "_wuji2_wrist_link", *hand_links(side)[1:]]:
            item = items[name]
            if name in forearm:
                parent = str(links[name].GetPath())
            else:
                parent = "/World/Wuji2/" + name
                ops[name] = UsdGeom.Xform.Define(stage, parent).AddTransformOp()
            prim = UsdGeom.Xform.Define(stage, parent + "/visualWuji2").GetPrim()
            prim.GetReferences().AddReference(Sdf.Reference(str(bundle._BUNDLE / item["asset"]), item["prim"]))
    cloth = JointCloth(stage, args.runtime / "cloth_joint_profile_v14.json")
    after = fingerprint()
    if before != after:
        raise RuntimeError("Wuji2 visuals modified physics or contact materials")
    report = dict(profile=manifest["profile"], manifest_sha256=checksum, retired=hidden,
                  physics_and_contact_before=before, physics_and_contact_after=after)
    (args.output / "ROBOT.json").write_text(json.dumps(report, indent=2))
    return ops, cloth


class Robot:
    def __init__(self, env, args, trajectory):
        self.env = env
        self.trace = trajectory
        roots = {side: next(str(r) for r in env._reference_robot_visual_roots
                            if str(r).endswith("/" + side.title() + "Robot")) for side in SIDES}
        if trajectory.hand == "sharpa":
            self.ops = appearance.install(env._stage, args, roots)
            self.cloth = None
        else:
            self.ops, self.cloth = install_wuji(env._stage, args, roots)
            self.update_cloth(0)  # Set points before Hydra synchronizes the new meshes.
        self.corrections = {}
        if "Screwdriver" in trajectory.poses:
            from pxr import Usd, UsdGeom, UsdPhysics
            # AS019's InteractiveScene may publish joint buffers a substep
            # apart from the visual sample. Correct only visual child transforms.
            for root in roots.values():
                for p in Usd.PrimRange(env._stage.GetPrimAtPath(root)):
                    name = p.GetName()
                    if (name not in trajectory.poses or not p.HasAPI(UsdPhysics.RigidBodyAPI)
                            or not name.startswith(("link", "attachment_"))):
                        continue
                    child = p.GetChild("visualW02") or p.GetChild("wrist_fisheye_flange_assembly_visual")
                    if not child:
                        child = p.GetChild("visuals").GetChild("BlenderVisuals")
                    xf = UsdGeom.Xformable(child)
                    base = np.array(xf.GetLocalTransformation()).T
                    self.corrections[name] = xf.MakeMatrixXform(), base

    def set_arms(self, index):
        for i, side in enumerate(SIDES):
            robot = self.env._robots[side]
            ids = [robot.joint_names.index(f"joint{j}_{side}") for j in range(1, 8)]
            q = robot.root_physx_view.get_dof_positions().clone()
            q[0, ids] = q.new_tensor(self.trace.q[index, i, :7])
            robot.write_joint_state_to_sim(q, self.env._torch.zeros_like(q))

    def update_cloth(self, index):
        self.cloth.update({name: matrix(sequence[index]) for name, sequence in self.trace.poses.items()})

    def update(self, index):
        from handson.sim.isaaclab.wrist_cable_visuals import update_wrist_cables
        poses = self.trace.poses
        appearance.apply_pose(self.ops, poses, index)
        if self.cloth:
            self.update_cloth(index)
        errors = {}
        for side in SIDES:
            robot = self.env._robots[side]
            robot.update(0.)
            links = robot.root_physx_view.get_link_transforms()[0].cpu().numpy()
            name = side + "_wrist_fisheye_mount"
            actual = links[robot.body_names.index(name)]
            if self.corrections:
                from pxr import Gf

                for link in [f"link{i}_{side}" for i in range(8)] + ["attachment_" + side]:
                    op, base = self.corrections[link]
                    native = matrix(links[robot.body_names.index(link)])
                    correction = np.linalg.solve(native, matrix(poses[link][index]))
                    op.Set(Gf.Matrix4d((correction @ base).T.tolist()))
                mount = native @ correction @ np.linalg.solve(native, matrix(actual))
                actual = np.r_[mount[:3, 3], Rotation.from_matrix(mount[:3, :3]).as_quat()]
            measured = poses[name][index]
            err = np.linalg.norm(actual[:3] - measured[:3])
            angle = (Rotation.from_quat(actual[3:]).inv() * Rotation.from_quat(measured[3:])).magnitude()
            if err > 5e-5 or angle > 5e-4:
                raise RuntimeError(f"Misaligned {name} at {index}: {err} m, {angle} rad")
            errors[side] = {"translation_m": float(err), "angle_rad": float(angle)}
        update_wrist_cables(self.env)
        return errors


def matrix(p):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(p[3:]).as_matrix()
    result[:3, 3] = p[:3]
    return result
