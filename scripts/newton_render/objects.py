"""Transfer recorded body and articulation coordinates into the visual scene."""
import numpy as np
from scipy.spatial.transform import Rotation


def resolve(path, views):
    leaf = path.rsplit("/", 1)[-1]
    # The Newton MJCF importer escapes body identifiers beginning with digits.
    for key in (path, leaf, leaf.removeprefix("tn__").removesuffix("_")):
        if key in views:
            return views[key]
    unique = {v.prim_paths[0]: v for v in views.values() if v.count == 1}
    if path in unique:
        return unique[path]
    matches = [v for p, v in unique.items() if p.endswith("/" + leaf)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"No unique scene body for {path} in {list(views)}")


def xyzw(row, scalar_first=True):
    if not np.isfinite(row[:7]).all() or abs(np.linalg.norm(row[3:7]) - 1.) > 1e-4:
        raise ValueError("Invalid task pose")
    return row[[0, 1, 2, 4, 5, 6, 3]] if scalar_first else row[:7]


class Objects:
    def __init__(self, env, trace):
        self.env = env
        self.trace = trace
        schema = trace.schema
        self.bodies = []
        self.arts = []
        self.table_bounds = None
        self.sim = next(iter(env._robots.values()))._physics_sim_view
        for i, path in enumerate(schema["rigid_body_names"]):
            if path.endswith("/c10_connector_support"):
                # Only the support variant has this wooden block. Use collection
                # dimensions and track the recorded body without adding physics.
                from pxr import UsdGeom
                self.support = UsdGeom.Xform.Define(env._stage, "/World/C10Support").AddTransformOp()
                wood = UsdGeom.Cube.Define(env._stage, "/World/C10Support/Wood")
                wood.CreateSizeAttr(2.)
                wood.AddScaleOp().Set((.016, .009, .020))
                wood.CreateDisplayColorAttr([(.52, .31, .14)])
                self.bodies.append((None, "support"))
                continue
            view = resolve(path, env._task_body_views)
            if path == "table" and env.task_name == "t22_pass_screwdriver":
                # AS019's recorded lens centres can start inside the solid table.
                # Evaluate in the table frame. Fabric owns its current world pose.
                from pxr import Usd, UsdGeom
                table = env._stage.GetPrimAtPath(view.prim_paths[0])
                mesh = table.GetChild("geometry").GetChild("mesh")
                cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
                bounds = cache.ComputeRelativeBound(mesh, table).ComputeAlignedRange()
                self.table_bounds = np.asarray([list(bounds.GetMin()), list(bounds.GetMax())])
            self.bodies.append((view, schema["rigid_body_sources"][i]))
        views = {k: v[0] for k, v in env._task_articulation_views.items()}
        for path in schema["articulation_names"]:
            source = schema["articulation_dof_names"][path]
            if source == ["soap_dispense_joint"] and not views:
                self.arts.append((None, [], path))
                continue
            if path not in [v.prim_paths[0] for v in views.values()] and env._stage.GetPrimAtPath(path):
                # Task-owned views (e.g. the micropipette box) can live outside
                # the generic reset map.
                views[path] = self.sim.create_articulation_view(path)
            view = resolve(path, views)
            target = list(view.shared_metatype.dof_names)
            pairs = []
            for j, name in enumerate(source):
                if name.startswith("P001FanPlanarSupportJoint:"):
                    continue  # The PhysX fan has a free root instead.
                pairs.append((j, target.index(name)))
            self.arts.append((view, pairs, path))

    def table_occlusion(self, camera):
        if self.table_bounds is None:
            return None
        pose = self.table_pose
        offset = np.asarray(camera)[:3, 3] - pose[:3]
        local = Rotation.from_quat(pose[3:]).inv().apply(offset)
        lo, hi = self.table_bounds
        if (lo <= local).all() and (local <= hi).all():
            return dict(camera_in_table_m=local.tolist(), bounds_m=self.table_bounds.tolist())
        return None

    def apply(self, frame):
        def set_row(view, getter, setter, values, columns=slice(None)):
            row = getter().clone()
            ids = self.env._torch.arange(view.count, dtype=self.env._torch.long, device=row.device)
            if view.count != 1 or not np.isfinite(values).all():
                raise ValueError(f"Invalid state for {view.prim_paths}")
            row[0, columns] = row.new_tensor(values)
            setter(row, ids)
            actual = getter()[0, columns].cpu().numpy()
            if not np.allclose(actual, values, atol=1e-5):
                raise RuntimeError(f"State readback failed for {view.prim_paths}: {actual} vs {values}")

        data = self.trace.task
        for i, (view, source) in enumerate(self.bodies):
            if not data["rigid_body_valid"][frame, i]:
                raise ValueError(f"Missing rigid state {i} at {frame}")
            # AS019 exports the Isaac Lab root tensor directly in XYZW.
            pose = xyzw(data["rigid_body_state"][frame, i], source != "isaaclab_root_state_w")
            if source == "isaaclab_root_state_w" and self.trace.hand == "sharpa":
                pose = self.trace.poses[view.prim_paths[0].split("/")[-1]][frame]
            if source == "support":
                from pxr import Gf
                matrix = Gf.Matrix4d(1)
                matrix.SetRotate(Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].astype(float))))
                matrix.SetTranslateOnly(Gf.Vec3d(*pose[:3].astype(float)))
                self.support.Set(matrix)
                continue
            set_row(view, view.get_transforms, view.set_transforms, pose)
            if self.table_bounds is not None and self.trace.schema["rigid_body_names"][i] == "table":
                self.table_pose = pose
        for i, (view, pairs, path) in enumerate(self.arts):
            if not data["articulation_root_valid"][frame, i]:
                raise ValueError(f"Missing articulation state {i} at {frame}")
            if view is None:
                from handson.sim.isaaclab.b320_bimanual_scene import KA020_PUMP_HEAD_CENTER_LOCAL_M
                if not data["articulation_dof_valid"][frame, i, 0]:
                    raise ValueError("Missing pump displacement")
                pose = xyzw(data["articulation_root_state"][frame, i])
                offset = np.array(KA020_PUMP_HEAD_CENTER_LOCAL_M)
                offset[2] += data["articulation_dof_position"][frame, i, 0]
                for name in ("soap_bottle", "soap_dispense_pad"):
                    body = self.env._task_body_views[name]
                    if name == "soap_dispense_pad":
                        pose[:3] += Rotation.from_quat(pose[3:]).apply(offset)
                    set_row(body, body.get_transforms, body.set_transforms, pose)
                continue
            if not view.shared_metatype.fixed_base:
                pose = xyzw(data["articulation_root_state"][frame, i])
                if path.endswith("/P001Fan"):
                    # P001 exposes the world-space centre after the four support DOFs.
                    pose = xyzw(self.trace.state[frame, 46:53], scalar_first=False)
                set_row(view, view.get_root_transforms, view.set_root_transforms, pose)
            if pairs:
                src, dst = map(list, zip(*pairs))
                if not data["articulation_dof_valid"][frame, i, src].all():
                    raise ValueError(f"Missing joint state {i} at {frame}")
                values = data["articulation_dof_position"][frame, i, src]
                set_row(view, view.get_dof_positions, view.set_dof_positions, values, dst)
