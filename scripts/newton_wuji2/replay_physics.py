#!/usr/bin/env python3
"""Replay a published Newton/Wuji2 A01, B03 or C05 episode in a fresh simulator."""

import argparse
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


TASK_MARKERS = {
    "a01_fruit_to_bucket": "DATASET_NEWTON_V1.json",
    "b03_peg_in_socket": "DATASET_NEWTON_CROSS_GPU_V2.json",
    "c05_move_mouse_click": "DATASET_NEWTON_V1.json",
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
    if task not in TASK_MARKERS:
        raise ValueError(f"Unsupported task {task!r}. Supported tasks: {', '.join(TASK_MARKERS)}")
    marker = read_object(episode / TASK_MARKERS[task])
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
    if not re.fullmatch(r"[0-9a-f]{40}", identity["commit"]):
        raise ValueError("Expected a full collector commit in replay_manifest.json")
    if type(identity.get("dirty")) is not bool:
        raise ValueError("Missing collector worktree provenance")
    if identity["dirty"] and not allow_dirty:
        raise ValueError("This recording used a modified collector worktree. Pass --allow-dirty-source "
                         "to compare it against the clean commit in the bundle.")
    environment = schema["environment_schema"]
    if environment.get("name") != "dexjoco.b03_newton_ground_truth" or environment["version"] not in (3, 4):
        raise ValueError("Expected Newton ground-truth schema v3 or v4")
    for name in ("newton_robot_joint_position", "newton_task_rigid_body_state", "newton_substep_robot_joint_target"):
        if environment.get("fields", {}).get(name, {}).get("physical_replay") is not True:
            raise ValueError(f"Missing physical trace comparison for {name}")
    for name, spec in environment["fields"].items():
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
    for metadata in data.glob("*/.zarray"):
        if metadata.parent.name != "succeed" and not metadata.parent.name.startswith(("newton_", "next_newton_")):
            continue
        spec = read_object(metadata)
        compressor = spec.get("compressor")
        if (not re.fullmatch(r"[<>=|]?[bifu][1248]", str(spec.get("dtype", "")))
                or spec.get("filters") not in (None, []) or spec.get("dimension_separator") not in (None, ".", "/")
                or compressor is not None and (not isinstance(compressor, dict) or compressor.get("id") != "blosc")):
            raise ValueError(f"Unsupported dtype or codec on recorded physics array {metadata.parent.name!r}")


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
    from physics_runtime import PIN, SUPPORTED_REVISIONS, materialize
    from physics_toolchain import command

    episode = args.episode.expanduser().resolve()
    report_base = episode.parent if Path.cwd().is_relative_to(episode) else Path.cwd()
    destination = (args.report or report_base / "physics-replay-reports" / (episode.name + ".json")).expanduser().resolve()
    if destination.is_relative_to(episode):
        raise ValueError("Choose a report destination outside the input episode")
    manifest, schema, meta = episode_metadata(episode, args.allow_dirty_source)
    revision = manifest["software"]["git"]["commit"]
    task = manifest["task"]["name"]
    if task not in SUPPORTED_REVISIONS.get(revision, ()):
        raise ValueError(f"No released {task} physics runtime for collector commit {revision}")
    cache = args.cache.expanduser().resolve()
    if cache.is_relative_to(episode):
        raise ValueError("Choose a runtime cache outside the input episode")
    source = materialize(args.bundle.expanduser().resolve(), revision, cache)
    bundle_sha256 = PIN.read_text(encoding="ascii").split()[0]
    with tempfile.TemporaryDirectory(prefix="handson-episode-") as temporary:
        tmp = Path(temporary)
        stage = tmp / "episode"
        prepare_episode(episode, stage, manifest, schema)
        driver_report = tmp / "result.json"
        argv, env = command(source, [str(source / "scripts/physics_replay.py"), str(stage),
                                     "--report", str(driver_report), "--extend-steps", "0"],
                            toolchain=args.toolchain, overlay=args.overlay, lab=args.lab)
        result = subprocess.run(argv, cwd=source, env=env)
        if driver_report.exists():
            report = read_object(driver_report, simulator_report=True)
        else:
            report = {"error": f"Simulator exited {result.returncode} before writing its report"}
    report["demo"] = str(episode)
    report["episode_id"] = meta["episode_id"]
    report["runtime_bundle_sha256"] = bundle_sha256
    report["environment_schema_version"] = schema["environment_schema"]["version"]
    report["recorded_target_label"] = manifest["recording"]["target_label"]
    report["collector_worktree_dirty"] = manifest["software"]["git"]["dirty"]
    report["certification_eligible"] = False
    report["verification_mode"] = (
        "clean_commit_comparison_for_modified_recording" if report["collector_worktree_dirty"]
        else "recorded_commit_open_loop"
    )
    report["passed"] = result.returncode == 0 and passed(report, revision, meta["step_count"])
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
    parser.add_argument("--lab", type=Path, help="pinned Isaac Lab source directory")
    parser.add_argument("--report", type=Path, help="JSON result (default: ./physics-replay-reports/)")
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
