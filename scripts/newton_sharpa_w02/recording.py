"""Read the recorded Steel body transforms without reconstructing the fingers via IK."""
import hashlib
import json
from pathlib import Path

import numpy as np

SIDES = ("right", "left")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hand_links(side):
    return [f"{side}_palm_link"] + [
        f"{side}_finger{i}_link{j}" for i in range(1, 6) for j in range(1, 5)
    ]


def validate(meta, newton):
    if (meta["hand_type"], meta["arm_type"], meta["sim_backend"]) != (
        "sharpa", "rokae", "isaacsim_newton"
    ):
        raise ValueError("Expected a ROKAE + Sharpa Newton episode")
    if (meta["data_fps"] != 30 or not np.isclose(newton["control_dt"], 1 / 30)
            or newton["physics_config"]["solver"]["solver"] != "SolverSteel"):
        raise ValueError("Expected a 30 Hz Steel recording")
    visual = newton["recorded_visual_state"]
    if (visual["field"], visual["pose_layout"], visual["frame_alignment"]) != (
        "newton_visual_body_pose", "world_xyz_quaternion_xyzw", "state_before_action"
    ):
        raise ValueError("Unsupported visual pose convention")
    if list(newton["robot_sides"]) != list(SIDES):
        raise ValueError("Unexpected robot order")
    labels = visual["body_labels"]
    slots = {}
    for side in SIDES:
        names = newton["robot_joint_names"][side]
        if len(names) != 27 or not all(name.startswith(side[0] + "_sharpa_") for name in names[7:]):
            raise ValueError("Expected the W02 20-joint hand")
        if any(n.split("_")[:2] != [f"joint{i}", side] for i, n in enumerate(names[:7], 1)):
            raise ValueError("Unexpected ROKAE joint order")
        # Some Steel recordings (including T22) use Isaac Lab's env_0 namespace.
        roots = ("/World/DexJoCoRobots/", f"/World/envs/env_0/{side.title()}Robot/")
        for name in hand_links(side) + [side + "_wrist_fisheye_mount"]:
            matches = [i for i, p in enumerate(labels)
                       if p.startswith(roots) and p.endswith("/" + name)]
            if len(matches) != 1:
                raise ValueError("Missing or duplicate recording link " + name)
            slots[name] = matches[0]
    return slots


def read_episode(folder):
    import zarr

    meta = json.loads((folder / "collection_meta.json").read_text())
    schema = json.loads((folder / "recording_schema.json").read_text())
    newton = schema["environment_schema"]["newton"]
    slots = validate(meta, newton)
    n = meta["step_count"]
    store = zarr.storage.ZipStore(str(folder / "replay.zarr.zip"), mode="r")
    try:
        data = zarr.open_group(store=store, mode="r")["data"]
        poses = data["newton_visual_body_pose"][:]
        robot = data["newton_robot_joint_position"]
        if robot.shape != (n, 2, 27):
            raise ValueError("Unexpected robot joint array shape")
        arms = robot[:, :, :7]
        states = data["state"][:]
    finally:
        store.close()
    count = len(newton["recorded_visual_state"]["body_labels"])
    if poses.shape != (n, count, 7) or arms.shape != (n, 2, 7) or states.ndim != 2 or len(states) != n or not n:
        raise ValueError("Recorded frame or link count mismatch")
    if not all(np.isfinite(x).all() for x in (poses, arms, states)):
        raise ValueError("Non-finite recording")
    if not np.allclose(np.linalg.norm(poses[:, :, 3:], axis=-1), 1, atol=1e-4):
        raise ValueError("Invalid body quaternions")
    return meta, states, arms.reshape(n, 14), {k: poses[:, i] for k, i in slots.items()}
