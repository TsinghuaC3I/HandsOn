"""Named Newton coordinates and world poses for offline visual replay."""
from pathlib import Path
import json
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from recording import SIDES, digest, validate

ARM_XML = {
    "left": "75f8fcc5ee8511b7384ebfdcabeaeaa170023e208480017f54544992d0251196",
    "right": "88522726c86b8d8468d596a018d0d1f75b4005ddd7ba9e60a0616398977c0861",
}


def wuji_poses(runtime, side, names, joints):
    """Vectorized FK for the fixed-base, zero-anchor hinge chains in the pinned MJCF."""
    path = runtime / "source/dexjoco/dexjoco/sim/envs/xmls" / f"rokae_wuji2_{side}.xml"
    if digest(path) != ARM_XML[side]:
        raise ValueError(f"Unrecognized kinematic model {path}")
    model = ElementTree.parse(path)
    names = [s.removesuffix("_1") if i < 7 else s for i, s in enumerate(names)]
    remaining = set(names)
    poses = {}

    def visit(body, origin, orientation):
        xyz = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
        quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
        pos = origin + orientation.apply(xyz)
        rot = orientation * Rotation.from_quat(quat[[1, 2, 3, 0]])
        for joint in body.findall("joint"):
            key = joint.attrib["name"]
            remaining.remove(key)
            axis = np.fromstring(joint.attrib["axis"], sep=" ")
            rot = rot * Rotation.from_rotvec(joints[:, names.index(key), None] * axis)
        poses[body.attrib["name"]] = np.column_stack((pos, rot.as_quat()))
        for child in body.findall("body"):
            visit(child, pos, rot)

    visit(model.find("worldbody/body"), np.zeros((len(joints), 3)), Rotation.identity(len(joints)))
    if remaining:
        raise ValueError(f"Unbound {side} coordinates {remaining}")
    return poses


class Trajectory:
    def __init__(self, episode: Path, runtime: Path):
        import zarr
        self.meta = json.loads((episode / "collection_meta.json").read_bytes())
        self.recording = json.loads((episode / "replay_manifest.json").read_bytes())["recording"]
        schema = json.loads((episode / "recording_schema.json").read_bytes())
        self.schema = newton = schema["environment_schema"]["newton"]
        self.hand = self.meta["hand_type"]
        self.count = n = self.meta["step_count"]
        if (self.hand not in ("wuji2", "sharpa") or self.meta["arm_type"] != "rokae"
                or self.meta["sim_backend"] != "isaacsim_newton" or self.meta["data_fps"] != 30
                or not np.isclose(newton["control_dt"], 1 / 30) or not n
                or tuple(newton["robot_sides"]) != SIDES):
            raise ValueError("Expected a 30 Hz bimanual ROKAE + Wuji2 or W02 Newton episode")
        with zarr.storage.ZipStore(str(episode / "replay.zarr.zip"), mode="r") as store:
            group = zarr.open_group(store=store, mode="r")["data"]
            self.state = group["state"][:]
            if self.state.ndim != 2 or len(self.state) != n or not np.isfinite(self.state).all():
                raise ValueError("Invalid recorded state sequence")
            self.q = group["newton_robot_joint_position"][:]
            if self.q.shape != (n, 2, 27) or not np.isfinite(self.q).all():
                raise ValueError("Missing or invalid recorded arm/hand coordinates")
            self.task = {key.removeprefix("newton_task_"): group[key][:] for key in (
                "newton_task_rigid_body_state", "newton_task_rigid_body_valid",
                "newton_task_articulation_root_state", "newton_task_articulation_root_valid",
                "newton_task_articulation_dof_position", "newton_task_articulation_dof_valid",
            ) if key in group}
            self.poses = {}
            if self.hand == "sharpa":
                slots = validate(self.meta, newton)
                if "as019" in self.meta["task_name"]:
                    labels = newton["recorded_visual_state"]["body_labels"]
                    for side in SIDES:
                        for name in [f"link{i}_{side}" for i in range(8)] + ["attachment_" + side]:
                            slot, = [i for i, path in enumerate(labels) if path.endswith("/" + name)]
                            slots[name] = slot
                    for key in ("Screwdriver", "Table"):
                        slot, = [i for i, path in enumerate(labels) if path.endswith("/" + key)]
                        slots[key] = slot
                visual = group["newton_visual_body_pose"][:]
                self.poses = {key: visual[:, slot] for key, slot in slots.items()}
        for i, side in enumerate(SIDES):
            names = newton["robot_joint_names"][side]
            if any(names[j].removesuffix("_1") != f"joint{j+1}_{side}" for j in range(7)):
                raise ValueError("Unexpected ROKAE joint order")
            if self.hand == "wuji2":
                self.poses.update(wuji_poses(runtime, side, names, self.q[:, i]))
        for name, p in self.poses.items():
            if (p.shape != (n, 7) or not np.isfinite(p).all()
                    or not np.allclose(np.linalg.norm(p[:, 3:], axis=1), 1, atol=1e-4)):
                raise ValueError(f"Invalid link poses for {name}")
