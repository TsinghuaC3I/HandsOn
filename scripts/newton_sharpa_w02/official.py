"""HandsOn scene and calibrated capture for the archived task state loader."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def task_name(source):
    from handson.tasks.registry import TASKS
    names = [name for name, spec in TASKS.items() if spec.checkpoint_name == source and name.startswith("t")]
    if len(names) != 1:
        raise ValueError(f"Expected a unique HandsOn task for {source}, got {names}")
    return names[0]


def install_scene(raw, name, seed, spp):
    from handson.sim.isaaclab import default_appearance, room_appearance, station_appearance, task_surfaces
    from handson.sim.isaaclab.render_assets import validate_assets

    stage = raw._stage
    assets = validate_assets()
    # Use HandsOn's individual scene functions. Its combined installer also
    # attaches a Wuji1 hand, which is unrelated to the recorded W02 links.
    task = SimpleNamespace(task_name=name, _stage=stage, _physics_backend=raw._physics_backend)
    surfaces = task_surfaces.apply(task)
    profile = dict(mode="randomized", task=name, seed=seed, spp=spp)
    room = room_appearance.apply(stage, raw._cameras, profile, assets / "materials",
                                 table_required=name != "t17_open_latched_door")
    station = station_appearance.apply(stage, assets / "station")
    hidden = default_appearance.hide_helpers(stage)
    default_appearance.configure_exposure()
    return dict(room=room, station=station, task_surfaces=surfaces, hidden_helpers=hidden)


class Capture:
    def __init__(self, raw):
        from handson.evaluation import cameras, camera_contracts
        from handson.sim.isaaclab import recording_cameras, calibrated_cameras
        self.raw = raw
        self.contract = camera_contracts.current()
        self.profile = recording_cameras.recording_camera_profile()
        self.masks = recording_cameras.wrist_obstruction_visibility_records(raw._stage)
        self.products = cameras.role_render_products(raw._cameras)
        cameras.prepare_toggle_safe_annotators(raw._cameras, self.products)
        cameras.canonicalize_stage_lights(raw, self.products)
        calibrated_cameras.verify(raw._cameras)
        for role, sensor in cameras.SENSORS.items():
            if raw._cameras[sensor]._handson_camera_spec != self.contract["cameras"][role]:
                raise RuntimeError(f"Unexpected camera calibration for {sensor}")

    def __call__(self, poses, index):
        import carb.settings
        from handson.evaluation import cameras
        from handson.sim.isaaclab import recording_cameras
        from handson.sim.isaaclab.compat import quat_wxyz_to_isaaclab

        raw = self.raw
        # The two models have identical attachment -> palm transforms. Use the
        # measured W02 world pose at this exact frame, including wrist roll.
        for side in ("left", "right"):
            key = "wrist_" + side
            p = poses[side + "_palm_link"][index]
            target = cameras.pose_matrix(p[:3], p[[6, 3, 4, 5]]) @ np.asarray(
                self.contract["cameras"][key]["nominal_camera_to_palm_opengl"])
            q = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
            kw = dict(device=raw._isaac_device, dtype=raw._torch.float32)
            raw._cameras[cameras.SENSORS[key]].set_world_poses(
                raw._torch.tensor(target[None, :3, 3], **kw),
                raw._torch.tensor(np.asarray(quat_wxyz_to_isaaclab(q))[None], **kw), convention="opengl")

        def mask(side):
            recording_cameras.set_wrist_obstructions_hidden(raw._stage, self.masks, side)

        def capture_one(role):
            sensor = raw._cameras[cameras.SENSORS[role]]
            for other, product in self.products.items():
                product.set_updates_enabled(other == role)
            for _ in range(6):
                raw._sim.render()
                ready = cameras.has_frame(sensor)
                if ready:
                    sensor.update(0., force_recompute=True)
            if not ready:
                raise RuntimeError(f"Missing camera image for {role}")
            return sensor.data.output["rgb"][0].detach().cpu().numpy()[..., :3]

        try:
            images, self.passes = cameras.capture_split_views(
                capture_one, mask, carb.settings.get_settings(), self.contract["photometry"])
        finally:
            for product in self.products.values():
                product.set_updates_enabled(True)
        return images

    def verify(self, receipt):
        from handson.sim.isaaclab import room_appearance, station_appearance, calibrated_cameras
        stage = self.raw._stage
        station_appearance.verify(stage, receipt["station"])
        return dict(room=room_appearance.verify(stage, receipt["room"]),
                    lens=calibrated_cameras.verify(self.raw._cameras), passes=self.passes)
