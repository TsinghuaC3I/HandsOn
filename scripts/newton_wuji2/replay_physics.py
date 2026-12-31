#!/usr/bin/env python3
"""Physically replay a published HandsOn Newton/Wuji2 episode in a fresh simulator."""

import argparse
import ast
from contextlib import ExitStack
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import stat
import sys
import tempfile
import zipfile
from pathlib import Path


GENERATION_MARKERS = {
    "nvidia_newton_v1": "DATASET_NEWTON_V1.json",
    "nvidia_newton_cross_gpu_v2": "DATASET_NEWTON_CROSS_GPU_V2.json",
}


def read_object(path, *, simulator_report=False):
    def nonfinite(value):
        if simulator_report:
            # Historical drivers report non-finite comparison errors as Infinity.
            return value
        raise ValueError(f"Invalid JSON number {value} in {path}")

    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=nonfinite)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def episode_metadata(episode, allow_dirty):
    manifest = read_object(episode / "replay_manifest.json")
    schema = read_object(episode / "recording_schema.json")
    meta = read_object(episode / "collection_meta.json")
    recording = manifest["recording"]
    task = manifest["task"]["name"]
    generation = recording.get("dataset_generation")
    marker_name = GENERATION_MARKERS.get(generation)
    if not marker_name or recording.get("dataset_marker_file", marker_name) != marker_name:
        raise ValueError(f"Unrecognized Newton recording generation or marker: {generation!r}")
    marker = read_object(episode / marker_name)
    if (manifest.get("format") != "dexjoco.replay_manifest"
            or recording["sim_backend"] != "isaacsim_newton" or recording["hand_type"] != "wuji2"
            or meta["task_name"] != task or not isinstance(meta.get("episode_id"), str)
            or recording["dataset_generation"] != marker["dataset_generation"]
            or recording.get("newton_physical_replay_available") is not True):
        raise ValueError("Inconsistent episode metadata or missing Newton/Wuji2 drive targets")
    for name in ("episode_id", "step_count"):
        for source in (recording, marker):
            if name in source and source[name] != meta[name]:
                raise ValueError(f"Recorded {name} differs from collection_meta.json")
    identity = manifest["software"]["git"]
    commit = identity["commit"]
    if commit is not None and (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)):
        raise ValueError("Invalid collector commit in replay_manifest.json")
    if commit is not None and type(identity.get("dirty")) is not bool:
        raise ValueError("Missing collector worktree provenance")
    if commit is None and (identity.get("status") != "unavailable" or identity.get("dirty") is not None):
        raise ValueError("Inconsistent provenance for missing collector commit")
    if identity["dirty"] and not allow_dirty:
        raise ValueError("This recording used a modified collector worktree. Pass --allow-dirty-source "
                         "to compare it against the clean commit in the bundle.")
    environment = schema["environment_schema"]
    if environment.get("name") != "dexjoco.b03_newton_ground_truth" or environment["version"] not in (3, 4):
        raise ValueError("Expected Newton ground-truth schema v3 or v4")
    fields = environment["fields"]
    for name in ("newton_robot_joint_position", "newton_substep_robot_joint_target"):
        if fields.get(name, {}).get("physical_replay") is not True:
            raise ValueError(f"Missing physical trace comparison for {name}")
    if not any(fields.get(name, {}).get("physical_replay") is True for name in (
        "newton_task_rigid_body_state", "newton_task_articulation_root_state"
    )):
        raise ValueError("Missing physical trace comparison for task bodies or articulations")
    for name, spec in fields.items():
        if not isinstance(spec, dict) or spec.get("physical_replay") is not True:
            continue
        limits = [spec.get("replay_atol", 0), *(spec.get("replay_tolerance") or {}).values()]
        if any(type(value) not in (float, int) or not math.isfinite(value) or value < 0 for value in limits):
            raise ValueError(f"Invalid recorded comparison tolerance for {name}")
    if type(meta["step_count"]) is not int or meta["step_count"] <= 0:
        raise ValueError("Invalid recorded step count")
    label = recording.get("target_label") or meta.get("target_label") or ""
    if (not isinstance(label, str)
            or recording.get("target_label") and meta.get("target_label") and label != meta["target_label"]):
        raise ValueError("Invalid or conflicting recorded target labels")
    recording["target_label"] = label
    return manifest, schema, meta


def recorded_source(episode, manifest, meta, collection):
    """Resolve recordings exported from a frozen source tree with no .git directory."""
    identity = manifest["software"]["git"]
    if identity["commit"] is not None:
        return identity["commit"], None
    task = manifest["task"]["name"]
    pins = collection["verified_sources"].get(task, {})
    if not pins:
        raise ValueError(f"No published source receipt for {task}")
    receipt = read_object(episode / "fourfinger_verified.json")
    provenance = receipt["provenance"]
    digest = provenance["source_manifest_sha256"]
    commit = pins.get(digest)
    if (not commit or commit != provenance.get("source_commit") or receipt.get("status") != "accepted"
            or receipt.get("saved_action_exactly_executed") is not True
            or receipt.get("frames") != meta["step_count"]
            or receipt.get("seed") != manifest["recording"]["episode_reset_seed"]):
        raise ValueError("Frozen source receipt does not match the published source and recording")
    return commit, digest


def unpack_zarr(archive, destination):
    """Read either the release's flat Zarr zip or a zip with a replay.zarr/ root."""
    with zipfile.ZipFile(archive) as packed:
        names = set(packed.namelist())
        if ".zgroup" in names:
            prefix = ""
        elif "replay.zarr/.zgroup" in names:
            prefix = "replay.zarr/"
        else:
            raise ValueError("The archive is missing its Zarr v2 group metadata")
        seen = set()
        destination = destination.resolve()
        for info in packed.infolist():
            name = info.filename.removesuffix("/")
            if prefix and name == "replay.zarr" and info.is_dir():
                continue
            if not name.startswith(prefix):
                raise ValueError(f"Unexpected member outside the Zarr root: {info.filename}")
            relative = name[len(prefix):]
            parts = relative.split("/")
            if (any(part in ("", ".", "..") for part in parts) or "\\" in relative
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError(f"Unsafe Zarr member: {info.filename}")
            dest = destination.joinpath(*parts).resolve()
            if not dest.is_relative_to(destination) or dest in seen:
                raise ValueError(f"Unsafe or duplicate Zarr member: {info.filename}")
            seen.add(dest)
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with packed.open(info) as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target)


def prepare_episode(episode, stage, manifest, schema):
    stage.mkdir()
    (stage / "replay_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (stage / "recording_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    store = episode / "replay.zarr"
    if store.is_dir():
        (stage / store.name).symlink_to(store, target_is_directory=True)
    else:
        unpack_zarr(episode / "replay.zarr.zip", stage / store.name)
    data = stage / "replay.zarr/data"
    if not (data / "succeed/.zarray").is_file():
        raise ValueError("The recording does not contain the recorded success flags")
    # Inspect metadata before Zarr instantiates codecs from the downloaded store.
    # Published physics arrays are numeric and use unfiltered Blosc or raw chunks.
    checked_fields = ("newton_", "dq_", "mobile_", "kitchen_")
    schema_fields = schema["environment_schema"]["fields"]
    for metadata in data.glob("*/.zarray"):
        field = metadata.parent.name.removeprefix("next_")
        if (field not in ("succeed", "action") and not field.startswith(checked_fields)
                and schema_fields.get(field, {}).get("physical_replay") is not True):
            continue
        spec = read_object(metadata)
        compressor = spec.get("compressor")
        if (not re.fullmatch(r"[<>=|]?[bifu][1248]", str(spec.get("dtype", "")))
                or spec.get("filters") not in (None, []) or spec.get("dimension_separator") not in (None, ".", "/")
                or compressor is not None and (not isinstance(compressor, dict) or compressor.get("id") != "blosc")):
            raise ValueError(f"Unsupported dtype or codec on recorded physics array {metadata.parent.name!r}")


def stage_table_appearance(episode, stage, manifest):
    appearance = manifest.get("assets", {}).get("table_appearance")
    if not appearance:
        return
    root = Path("replay_assets/table_material")
    layer = Path(appearance["layer"])
    textures = appearance["textures"]
    if layer.parent != root or any(Path(name).name != name for name in textures):
        raise ValueError("Expected episode-local table materials")
    for relative in [layer, *(root / name for name in textures)]:
        source = (episode / relative).resolve(strict=True)
        if not source.is_relative_to(episode.resolve()) or not source.is_file():
            raise ValueError(f"Invalid episode material: {relative}")
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        digest = appearance["sha256"] if relative == layer else textures[relative.name]
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Recorded table asset checksum mismatch: {relative}")
        # The original material loader finds normal, roughness and metalness
        # companions by substituting the suffix of the color map. The archive
        # prepends a different content digest to each map.
        name = re.fullmatch(r"[0-9a-f]{12}_(.+_2K-JPG_(?:Color|NormalGL|Roughness|Metalness)\.jpg)", target.name)
        if name:
            os.link(target, target.with_name(name.group(1)))


def scene_reset_behavior(source):
    """Read the verified collector's Newton reset guard without importing Isaac."""
    path = source / "dexjoco/dexjoco/sim/isaaclab/bimanual_assembly_env.py"
    module = ast.parse(path.read_bytes(), filename=str(path))
    for cls in module.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != "BimanualAssemblyIsaacLabEnv":
            continue
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef) or method.name != "reset":
                continue
            for branch in method.body:
                if not isinstance(branch, ast.If):
                    continue
                if not any(isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                           and ast.unparse(stmt.value.func) == "self.hard_reset_scene" for stmt in branch.body):
                    continue
                if any(isinstance(test, ast.Attribute) and test.attr == "_newton_initial_reset_complete"
                       for test in ast.walk(branch.test)):
                    return "rebuild_after_first_reset"
                return "rebuild_on_first_reset"
            return "no_scene_rebuild"
    raise ValueError("Collector is missing BimanualAssemblyIsaacLabEnv.reset")


def bc011_pen(contract):
    """Read the selected pen from the collector's two-model reset contract."""
    index = contract.get("bc011_pen_variant_index")
    variants = contract.get("bc011_pen_variants")
    asset = contract.get("bc011_pen_variant")
    if (type(index) is not int or index not in (0, 1)
            or not isinstance(variants, list) or len(variants) != 2
            or not all(isinstance(item, str) and item for item in variants)
            or variants[0] == variants[1] or variants[index] != asset):
        raise ValueError("Invalid BC011 pen model or index in the reset contract")
    return {"index": index, "asset": asset}


def bc011_replay_driver(driver):
    """Read the final native pen model from the runtime schema, on all BC011 revisions."""
    source = driver.read_text(encoding="utf-8")
    schema_read = "        runtime_schema = raw_env.get_recording_schema() or {}\n"
    if source.count(schema_read) != 1:
        raise ValueError("BC011 driver has no unique final runtime schema read")
    check = '''        model_keys = ("bc011_pen_variant", "bc011_pen_variant_index", "bc011_pen_variants")
        live = runtime_schema.get("reset_replay_contract", {})
        expected = environment_schema["reset_replay_contract"]
        report["replay_pen"] = {"asset": live.get("bc011_pen_variant"), "index": live.get("bc011_pen_variant_index")}
        if type(report["replay_pen"]["index"]) is not int or any(live.get(k) != expected[k] for k in model_keys):
            raise ValueError(f"BC011 scene selected a different pen model: {report['replay_pen']}")
'''
    # The collector's own script looks up assets and modules relative to its
    # scripts directory. The verified original remains intact beside this copy.
    probed = driver.with_name("physics_replay_bc011.py")
    probed.write_text(source.replace(schema_read, schema_read + check), encoding="utf-8")
    return probed


def fu015_replay_driver(driver):
    """Give the laptop's native contact-gated hinge the operator's TCP command."""
    source = driver.read_text(encoding="utf-8")
    loop = "        for index in range(step_count):\n"
    if source.count(loop) != 1:
        raise ValueError("FU015 driver has no unique recorded control loop")
    # The robot still receives its recorded joint drives inside that loop. The
    # hinge controller also reads the commanded wrist height on each live step.
    collect = '''        actions = data["action"]
        if (recording.get("action_storage_layout") != "right_pose_hand_then_left_pose_hand"
                or actions.shape != (report["steps_recorded"], 54)):
            raise ValueError("FU015 requires the recorded 54-value right/left operator commands")
        report["task_operator_input"] = "recorded_action_for_native_hinge_controller"
'''
    apply = '''            action = actions[index]
            if not np.isfinite(action).all():
                raise ValueError(f"Invalid FU015 operator command at step {index}")
            raw_env._apply_action({"right": action[:27], "left": action[27:]})
'''
    adapted = driver.with_name("physics_replay_fu015.py")
    adapted.write_text(source.replace(loop, collect + loop + apply), encoding="utf-8")
    return adapted


def lw_replay_driver(driver):
    """Run the collector's own stable-origin gate after the final seeded reset."""
    source = driver.read_text(encoding="utf-8")
    reset = "        observation, _info = env.reset(**_episode_reset_kwargs(recording))\n"
    if source.count(reset) != 1:
        raise ValueError("LW driver has no unique final episode reset")
    stabilize = '''        from dexjoco.sim.isaaclab.recording_origin import stabilize_recording_origin
        observation, _info = stabilize_recording_origin(env, observation, _info)
        origin = _info.get("physical_recording_origin", {})
        if origin.get("task_recording_origin_acceptance", {}).get("accepted") is not True:
            raise ValueError("Collector did not accept the required stable recording origin")
        report["native_stable_recording_origin"] = {
            "accepted": True,
            "physics_steps": origin["physics_steps"],
            "stable_steps_required": origin["stable_steps_required"],
            "stable_steps_observed": origin["stable_steps_observed"],
            "final_velocity_exact_zero": origin["final_boundary_task_and_joint_velocity_exact_zero"],
        }
'''
    adapted = driver.with_name("physics_replay_lw.py")
    adapted.write_text(source.replace(reset, reset + stabilize), encoding="utf-8")
    return adapted


def prior_resets_for(recording, reset_behavior, *, alternating_pen=False):
    # The first external reset already reconstructs the scene on older collectors.
    # Only the later guard needs a warm-up to take that same path with the episode seed.
    generation = recording.get("source_scene_generation")
    if alternating_pen and recording.get("randomize") is True:
        if (reset_behavior != "rebuild_after_first_reset"
                or recording.get("source_scene_rebuild_per_reset") is not True
                or type(generation) is not int or generation < 0):
            raise ValueError("BC011 is missing its recorded scene rebuild history")
        # Each rebuild excludes the previous pen from a two-entry catalog.
        # One or two rebuilds recover the recorded parity while still taking
        # the native hard-reset path with the episode's own seed.
        return 0 if generation == 0 else 2 - generation % 2
    return int(reset_behavior == "rebuild_after_first_reset"
               and recording.get("source_scene_rebuild_per_reset") is True
               and type(generation) is int and generation > 0)


def passed(report, revision, expected_steps):
    return (
        report.get("passed") is True
        and report.get("replay_commit") == revision
        and report.get("exact_render") is True
        and report.get("extended_hold_success_after_steps") is None
        and report.get("steps_recorded") == report.get("steps_executed") == expected_steps
        and report.get("trace_within_tolerance") is True
        and report.get("reset_violations") == {}
        and report.get("state_writes_after_action_start") == 0
        and report.get("replay_task_success") is True
        and type(report.get("source_first_success_step")) is int
        and 0 <= report["source_first_success_step"] < expected_steps
        and report["source_first_success_step"] == report.get("replay_first_success_step")
    )


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".replay-", delete=False) as temporary:
        name = Path(temporary.name)
        try:
            json.dump(data, temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.flush()
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def run(args):
    from physics_runtime import COLLECTION, PIN, SUPPORTED_REVISIONS, materialize, writable_checkout
    from physics_toolchain import command

    episode = args.episode.expanduser().resolve()
    report_base = episode.parent if Path.cwd().is_relative_to(episode) else Path.cwd()
    destination = (args.report or report_base / "physics-replay-reports" / (episode.name + ".json")).expanduser().resolve()
    if destination.is_relative_to(episode):
        raise ValueError("Choose a report destination outside the input episode")
    manifest, schema, meta = episode_metadata(episode, args.allow_dirty_source)
    task = manifest["task"]["name"]
    if COLLECTION["tasks"].get(task, {}).get("dataset_generation") != manifest["recording"]["dataset_generation"]:
        raise ValueError(f"No released {task} physics runtime for this dataset generation")
    revision, receipt_digest = recorded_source(episode, manifest, meta, COLLECTION)
    if task not in SUPPORTED_REVISIONS.get(revision, ()):
        raise ValueError(f"No released {task} physics runtime for collector commit {revision}")
    cache = args.cache.expanduser().resolve()
    if cache.is_relative_to(episode):
        raise ValueError("Choose a runtime cache outside the input episode")
    render_dir = args.render_dir
    if args.render:
        render_dir = report_base / "physics-replay-videos" / episode.name
    if render_dir is not None:
        render_dir = render_dir.expanduser().resolve()
        if render_dir.is_relative_to(episode) or destination.is_relative_to(render_dir):
            raise ValueError("Choose a separate video directory outside the input episode")
        if render_dir.exists() and (not render_dir.is_dir() or any(render_dir.iterdir())):
            raise ValueError(f"Video output already contains files: {render_dir}")
    snapshot = materialize(args.bundle.expanduser().resolve(), revision, cache)
    bundle_sha256 = PIN.read_text(encoding="ascii").split()[0]
    with ExitStack() as staging:
        checkout = staging.enter_context(tempfile.TemporaryDirectory(dir=cache, prefix="handson-run-"))
        source = writable_checkout(snapshot, Path(checkout) / "collector")
        temporary = staging.enter_context(tempfile.TemporaryDirectory(prefix="handson-episode-"))
        tmp = Path(temporary)
        stage = tmp / "episode"
        prepare_episode(episode, stage, manifest, schema)
        driver_report = tmp / "result.json"
        recording = manifest["recording"]
        reset_behavior = scene_reset_behavior(source)
        pen = None
        if task == "b320_slim_object_stable_handover":
            pen = bc011_pen(recording["reset_replay_contract"])
            if pen != bc011_pen(schema["environment_schema"]["reset_replay_contract"]):
                raise ValueError("BC011 pen model differs between recording manifest and schema")
        prior_resets = prior_resets_for(recording, reset_behavior, alternating_pen=pen is not None)
        driver = source / "scripts/physics_replay.py"
        origin_key = "lw_requires_stable_recording_origin"
        lw_origin = recording.get("reset_replay_contract", {}).get(origin_key)
        if lw_origin != schema["environment_schema"].get("reset_replay_contract", {}).get(origin_key):
            raise ValueError("LW stable-origin requirement differs between recording manifest and schema")
        if pen is not None:
            driver = bc011_replay_driver(driver)
        elif task == "bench320_fu015_laptop_base_stabilized_open":
            driver = fu015_replay_driver(driver)
        elif lw_origin is True:
            driver = lw_replay_driver(driver)
        driver_args = [str(driver), str(stage),
                       "--report", str(driver_report), "--extend-steps", "0", "--prior-resets", str(prior_resets)]
        appearance = manifest.get("assets", {}).get("table_appearance") or {}
        pbr_colors = [name for name in appearance.get("textures", {}) if name.endswith("_2K-JPG_Color.jpg")]
        if render_dir is not None or pbr_colors:
            stage_table_appearance(episode, stage, manifest)
        if pbr_colors:
            if len(pbr_colors) != 1 or not re.fullmatch(r"[a-f0-9]{12}_.+", pbr_colors[0]):
                raise ValueError("Expected one archived ambientCG color map")
            table_receipt = tmp / "table-selection.json"
            driver_args[:0] = [str(Path(__file__).with_name("physics_driver_adapter.py")), str(table_receipt)]
        if render_dir is not None:
            render_dir.parent.mkdir(parents=True, exist_ok=True)
            staged_videos = Path(staging.enter_context(tempfile.TemporaryDirectory(
                dir=render_dir.parent, prefix=".handson-videos-")))
            driver_args.extend(["--render-dir", str(staged_videos)])
        if args.warp_sm89:
            driver_args.insert(0, str(Path(__file__).resolve().with_name("warp_sm89.py")))
        argv, env = command(source, driver_args, toolchain=args.toolchain, overlay=args.overlay, lab=args.lab,
                            numpy_version=manifest["software"].get("numpy"))
        # Scene conversion writes USD and mesh aliases. Each process needs its
        # own writable cache even when many episodes share the same Git source.
        env["DEXJOCO_ISAACLAB_CACHE"] = str(tmp / "scene-cache")
        background = manifest.get("environment", {}).get("variables", {}).get("DEXJOCO_BACKGROUND_MODE")
        if background == "off":
            env["DEXJOCO_BACKGROUND_MODE"] = background
        result = subprocess.run(argv, cwd=source, env=env)
        if driver_report.exists():
            report = read_object(driver_report, simulator_report=True)
        else:
            report = {"error": f"Simulator exited {result.returncode} before writing its report"}
        if pen is not None:
            report.update(recorded_pen=pen, pen_selection_match=report.get("replay_pen") == pen)
        if pbr_colors:
            chosen = read_object(table_receipt) if table_receipt.exists() else {}
            expected_color = pbr_colors[0].split("_", 1)[1]
            report["table_color_selections"] = chosen
            report["recorded_table_color"] = expected_color
            report["table_selection_match"] = bool(chosen) and all(
                chosen.get(binding) == expected_color for binding in appearance["bindings"]
            )
        if render_dir is not None:
            videos = report.setdefault("videos", {})
            frames = videos.get("frames", {})
            report["videos_complete"] = all(
                frames.get(view) == meta["step_count"] and (staged_videos / f"{view}.mp4").is_file()
                and (staged_videos / f"{view}.mp4").stat().st_size > 0 for view in ("main", "wrist_left", "wrist_right")
            )
            videos.pop("dir", None)
            if report["videos_complete"]:
                staged_videos.replace(render_dir)
                videos["dir"] = str(render_dir)
    report["demo"] = str(episode)
    report["episode_id"] = meta["episode_id"]
    report["prior_resets_requested"] = prior_resets
    report["collector_scene_reset_behavior"] = reset_behavior
    report["source_scene_rebuild_per_reset"] = recording.get("source_scene_rebuild_per_reset")
    report["source_scene_generation"] = recording.get("source_scene_generation")
    report["source_episode_reset_ordinal"] = recording.get("episode_reset_ordinal")
    report["runtime_bundle_sha256"] = bundle_sha256
    report["environment_schema_version"] = schema["environment_schema"]["version"]
    report["recorded_target_label"] = manifest["recording"]["target_label"]
    report["collector_worktree_dirty"] = manifest["software"]["git"]["dirty"]
    report["certification_eligible"] = False
    if args.warp_sm89:
        report["requested_warp_ptx_target_arch"] = 89
    if receipt_digest:
        report["source_manifest_sha256"] = receipt_digest
        report["verification_mode"] = "recorded_frozen_source_open_loop"
    else:
        report["verification_mode"] = (
            "clean_commit_comparison_for_modified_recording" if report["collector_worktree_dirty"]
            else "recorded_commit_open_loop"
        )
    report["passed"] = result.returncode == 0 and passed(report, revision, meta["step_count"])
    if pen is not None:
        report["passed"] = report["passed"] and report["pen_selection_match"]
    if pbr_colors:
        report["passed"] = report["passed"] and report["table_selection_match"]
    if render_dir is not None:
        report["passed"] = report["passed"] and report["videos_complete"]
    write_report(destination, report)
    status = "PASS" if report["passed"] else "FAIL"
    print(f"{status} {meta['episode_id']} ({report['verification_mode']}) -> {destination}", flush=True)
    return 0 if report["passed"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--bundle", type=Path, default=os.environ.get("HANDSON_NEWTON_PHYSICS_BUNDLE"),
                        help="physical runtime archive (or set HANDSON_NEWTON_PHYSICS_BUNDLE)")
    parser.add_argument("--cache", type=Path,
                        default=Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
                        / "handson/newton-physics", help="cache for verified collector sources")
    parser.add_argument("--toolchain", type=Path, help="Isaac Sim 6.0.1 toolchain directory")
    parser.add_argument("--overlay", type=Path, help="pinned Newton/Warp overlay directory")
    parser.add_argument("--warp-sm89", action="store_true",
                        help="Request sm_89 PTX for Warp on newer GPUs when replaying Ada recordings")
    parser.add_argument("--lab", type=Path, help="pinned Isaac Lab source directory")
    parser.add_argument("--report", type=Path, help="JSON result (default: ./physics-replay-reports/)")
    video = parser.add_mutually_exclusive_group()
    video.add_argument("--render-dir", type=Path, help="write the three physical replay MP4s into a new or empty directory")
    video.add_argument("--render", action="store_true", help="write videos to ./physics-replay-videos/EPISODE/")
    parser.add_argument("--allow-dirty-source", action="store_true",
                        help="compare a modified-worktree recording with the archived clean revision")
    args = parser.parse_args(argv)
    if not args.bundle:
        parser.error("supply --bundle or set HANDSON_NEWTON_PHYSICS_BUNDLE")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile) as exc:
        print(f"Physical replay: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
