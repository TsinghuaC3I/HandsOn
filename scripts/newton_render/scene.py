"""Create the matching HandsOn task in a dedicated visual replay process."""
import os
from contextlib import nullcontext


def laptop_table_sensor():
    """The FU015 table is also a contact sensor in the native 5.1 constructor."""
    from unittest.mock import patch
    from handson.sim.isaaclab.fu015_collection_env import HandsOnFU015IsaacLabEnv as Laptop

    configure = Laptop._configure_task_specific_contact_reporting

    def include_table(env):
        from pxr import PhysxSchema
        count = configure(env)
        table = env._find_rigid_body_prim("table")
        if not table.HasAPI(PhysxSchema.PhysxContactReportAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(table).CreateThresholdAttr(0.)
            count += 1
        return count

    return patch.object(Laptop, "_configure_task_specific_contact_reporting", include_table)


def build(task, seed, reset_seed, output, spp):
    from handson.evaluation import native, task_contracts, cameras
    from handson.sim.isaaclab import calibrated_cameras
    from handson.tasks.registry import TASKS

    task_contracts.configure(task)
    os.environ.update(
        HANDSON_ISAACLAB_CACHE=str(output / "scene-cache"),
        HANDSON_BACKGROUND_MODE="off",
        HANDSON_ISAACLAB_DEFER_CAMERA_RENDER="0",
        HANDSON_ISAACLAB_REQUIRE_REAL_RECORDING_CAMERAS="1",
        HANDSON_RECORD_NEWTON_GROUND_TRUTH="0",
        HANDSON_RECORD_PHYSX_GROUND_TRUTH="0",
        HANDSON_STABLE_RECORDING_ORIGIN="0",
        HANDSON_ISAACSIM_ULTRA_RENDERING="1",
        HANDSON_ISAACSIM_OPTIX_DENOISER="1",
        HANDSON_ISAACSIM_PATH_TRACING_SPP=str(spp),
        HANDSON_ISAACSIM_PATH_TRACING_TOTAL_SPP=str(spp),
        HANDSON_ISAACSIM_ACCURATE_CAMERA_VISIBILITY="1",
    )
    cameras.install_launcher()
    calibrated_cameras.install()
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    cameras.install_native_camera_creation(HandsOnABCIsaacLabEnv)
    adapter = TASKS[task].evaluation_adapter(None)
    adapter.prepare_cameras()
    adapter.prepare(output)
    # D02 adopts its constructed state and cannot reset in place on Kit 5.1.
    with laptop_table_sensor() if task.startswith("t16_") else nullcontext():
        env, wrapped, config = native.construct(task, reset_seed if task.startswith("t12_") else seed)
    if not env._cameras:
        env._init_recording_cameras()
    env.reset(seed=reset_seed)
    env.image_obs = False
    return env, wrapped, config
