"""Build the release ZIP from a maintainer's complete collector Git and LFS stores."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import posixpath
import re
import subprocess
import tempfile
from functools import lru_cache
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from physics_driver_adapter import adapt_driver
from physics_runtime import A01, B03, C05, BUNDLE_NAME, SUPPORTED_REVISIONS, stream_hash

XML = "dexjoco/dexjoco/sim/envs/xmls/"
DRIVER = "scripts/newton_wuji2_physical_replay.py"
FALLBACK_DRIVER = "fa9c9275813163e745d215cf1da2e5e9627d5b98"
SCRIPTS = {
    "scripts/run_newton_gpu_to_gpu.sh",
    "scripts/newton_wuji2_box_texture.py",
    "scripts/install_table_materials.py",
    "scripts/record_demos_zarr.py",
    "scripts/replay_b03_newton_physics.py",
    "scripts/install_newton_gpu_to_gpu_overlay.sh",
    "scripts/patches/newton_gpu_to_gpu_v1/b03_qd_projection.patch",
}
PUBLIC_NOTICES = [
    "NOTICE", "LICENSE", "docs/robot-assets.md", "docs/robot-assets.bib",
    "handson/handson/assets/robots/rokae_ar5/LICENSE",
    "handson/handson/assets/robots/rokae_ar5/NOTICE",
    "handson/handson/assets/robots/rokae_ar5/SOURCE.json",
    "handson/handson/assets/robots/rokae_ar5/upstream/package.xml",
    "handson/handson/assets/robots/wuji1/LICENSE.wuji-description",
    "handson/handson/assets/robots/wuji1/SOURCE.json",
    "handson/handson/assets/robots/wuji2/SOURCE.json",
]


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def git_tree(repo, commit):
    entries = {}
    for row in git(repo, "ls-tree", "-rz", commit).split(b"\0"):
        if row:
            entry, name = row.decode().split("\t", 1)
            mode, kind, blob = entry.split()
            if kind == "blob" and mode in {"100644", "100755"}:
                entries[name] = (int(mode[-3:], 8), blob)
    return entries


def select(path, tasks):
    if path == "dexjoco/dexjoco/tasks/user_kitchen/catalog.json":
        return True
    if path.startswith("configs/multi_task/") and Path(path).stem in tasks:
        return True
    if path in SCRIPTS or path == "LICENSE" or path == "dexjoco/dexjoco/__init__.py":
        return True
    if path.startswith(("configs/cameras/", "configs/isaacsim/")):
        return path.endswith((".yaml", ".toml", ".kit", ".json"))
    if path.startswith("dexjoco/dexjoco/sim/envs/rokae_wuji_ik_replay/assets/rokae/"):
        return True
    if path.startswith(XML):
        rel = path.removeprefix(XML)
        # The base ABC environment reads the lunchbox geometry at module import.
        if rel in {"gen2_lunchbox_lid_objects.xml", "gen5_package_box_stacking/geometry.json"}:
            return True
        if rel.startswith("table_arena/textures/"):
            return rel.endswith(".png")
        family = rel.split("/", 1)[0]
        if family in {"wuji_hand1", "wuji_hand2", "wrist_fisheye", "wuji_attachment", "rokae_arm"}:
            return not rel.lower().endswith((".step", ".stp")) and "AR5-5_07" not in rel
        return False  # Collect model-specific meshes, textures and XML includes below.
    return False


def collector_module(module):
    if module == "dexjoco" or module.startswith("dexjoco."):
        return "dexjoco/" + module.replace(".", "/")
    if module == "taskdev" or module.startswith("taskdev."):
        return module.replace(".", "/")
    return None


def import_call(node):
    return isinstance(node, ast.Call) and node.args and (
        isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__")
        or isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")


@lru_cache(maxsize=8192)
def module_imports(repo, oid, name):
    """Include imports inside scene setup, reset and control methods as well as top-level imports."""
    dependencies = set()
    package = name.rsplit("/", 1)[0].split("/")
    tree = ast.parse(git(repo, "cat-file", "blob", oid))
    # Some scene loaders implement load("scene_contract") using a fixed
    # package prefix plus their argument in import_module().
    wrappers = {}
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or not function.args.args:
            continue
        for statement in function.body:
            if not isinstance(statement, ast.Return) or not import_call(statement.value):
                continue
            target = statement.value.args[0]
            if (isinstance(target, ast.BinOp) and isinstance(target.op, ast.Add)
                    and isinstance(target.left, ast.Constant) and isinstance(target.left.value, str)
                    and isinstance(target.right, ast.Name) and target.right.id == function.args.args[0].arg):
                wrappers[function.name] = target.left.value
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[:len(package) - node.level + 1]
                if node.module:
                    base.extend(node.module.split("."))
                stem = "/".join(base)
            else:
                stem = collector_module(node.module or "")
            if stem:
                dependencies.add(stem)
                dependencies.update(stem + "/" + item.name for item in node.names if item.name != "*")
        elif isinstance(node, ast.Import):
            dependencies.update(filter(None, (collector_module(item.name) for item in node.names)))
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            target = node.args[0].value
            helper = node.func.id if isinstance(node.func, ast.Name) else None
            if isinstance(target, str) and (import_call(node) or helper in wrappers):
                module = collector_module(wrappers.get(helper, "") + target)
                if module:
                    dependencies.add(module)
    return dependencies


def runtime_sources(repo, commit, entries, tasks, modules, scene_paths=()):
    package = "dexjoco/dexjoco/"
    selected = set(modules["shared"])
    for task in tasks:
        selected.update(modules.get(task, ()))
    task_dirs = tuple(package + "tasks/" + task + "/" for task in tasks)
    seeds = {package + name for name in selected}
    seeds.update(p for p in entries if p.startswith(task_dirs) and p.endswith(".py"))
    seeds.update(p for p in scene_paths if p.endswith(".py") and (
        p.startswith(package) or p.startswith("taskdev/") and "/assets/" not in p))

    # The recording identity hashes some files without importing them. Use
    # the exact list from this revision to preserve the recorded fingerprint.
    identity = "dexjoco/dexjoco/sim/isaaclab/newton_determinism.py"
    tree = ast.parse(git(repo, "show", commit + ":" + identity))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_B03_PHYSICS_SOURCE_PATHS"):
            fingerprint_files = ast.literal_eval(node.value)
            if not isinstance(fingerprint_files, tuple) or not all(
                    isinstance(path, str) and path in entries for path in fingerprint_files):
                raise ValueError(f"Invalid collector physics fingerprint paths in {commit}")
            seeds.update(p for p in fingerprint_files if p.startswith(package) and p.endswith(".py"))
            break
    else:
        raise ValueError(f"Missing collector physics fingerprint paths in {commit}")

    paths = set()
    pending = list(seeds.intersection(entries))
    while pending:
        name = pending.pop()
        if name in paths:
            continue
        paths.add(name)
        for parent in Path(name).parents:
            init = str(parent / "__init__.py")
            if init in entries and init not in paths:
                pending.append(init)
        for stem in module_imports(repo, entries[name][1], name):
            for filename in (stem + ".py", stem + "/__init__.py"):
                if filename in entries and filename not in paths:
                    pending.append(filename)
    paths.update(fingerprint_files)
    for name in tuple(paths):
        if name in entries and name.endswith(".py"):
            paths.update(str(parent / "__init__.py") for parent in Path(name).parents)
    return paths.intersection(entries)


@lru_cache(maxsize=2048)
def scene_literals(repo, oid):
    # Scene keys declared directly in a historical registry take precedence
    # over the families it imports for B320, long-horizon and articulated tasks.
    data = git(repo, "cat-file", "blob", oid)
    tree = ast.parse(data)
    result = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (isinstance(key, ast.Constant) and isinstance(key.value, str)
                        and isinstance(value, ast.Constant) and isinstance(value.value, str)
                        and value.value.endswith("_wuji1.xml")):
                    result[key.value] = value.value
    return result


def task_scene(repo, entries, task):
    prefix = "dexjoco/dexjoco/sim/isaaclab/"
    for module in ("task_preview", "d_collection_scene", "b320_bimanual_scene"):
        entry = entries.get(prefix + module + ".py")
        if entry and task in (scenes := scene_literals(repo, entry[1])):
            return scenes[task]
    if task == "b320_low_compression_carton_carry":
        name = "b320_bc004_carton_carry"
        if XML + f"arena_arm_hand_{name}_rokae_wuji1.xml" not in entries:
            name = "b320_bimanual_benchmark"
    elif task.startswith("b320_"):
        name = "b320_bimanual_benchmark"
    elif task.startswith(("d06_", "d09_")):
        name = "d_long_horizon"
    elif task.startswith(("g08_", "g10_")):
        name = "lw_native_articulation"
    elif task.startswith("g02_"):
        name = "g02_repair_close_device"
    else:
        raise ValueError(f"Unknown historical physics scene for {task}")
    return f"arena_arm_hand_{name}_rokae_wuji1.xml"


def scene_assets(tasks):
    """USD scenes and task-local resources resolved at runtime outside MJCF."""
    usd = "dexjoco/dexjoco/sim/envs/usd/"
    prefixes = set()
    for task in tasks:
        local = task.replace("b320_as019_", "bench320_as019_")
        owner = "taskdev/tasks/" + local + "/"
        prefixes.update((owner + "assets/", owner + "scene/", owner + "scene_contract.py",
                         owner + "scene_runtime.py", owner + "scene_manifest.json",
                         "dexjoco/dexjoco/sim/isaaclab/usd/" + task + "/"))
        if task.startswith("b320_") and not task.startswith(("b320_as0", "b320_hs005")):
            prefixes.add(usd + "b320_bimanual_benchmark/")
        if task in ("b320_cup_stabilized_faucet_open", "b320_hs005_sink_bottle_stabilized_scrub"):
            hs005 = "taskdev/tasks/bench320_hs005_sink_bottle_stabilized_scrub/"
            prefixes.update((hs005 + "assets/", hs005 + "scene/"))
        if task == "b320_synchronized_salt_pepper_placement":
            # BC014 composes FU015's kitchen as a render-only USD layer on startup.
            prefixes.add("taskdev/tasks/bench320_fu015_laptop_base_stabilized_open/assets/modern_kitchen_visthetique/")
        if task == "b320_dual_drawer_synchronized_open":
            prefixes.update((usd + "b320_bc017_wooden_drawer/", "taskdev/tasks/bench320_fu001_synchronized_double_cabinet_open/assets/"))
        if task.startswith(("g08_", "g10_")):
            prefixes.add(usd + "lw_native_articulation/")
        if task.startswith("g02_"):
            prefixes.add(usd + "g02_repair_close_device/")
        if task == "c10_two_stage_charging":
            prefixes.add(usd + "g06_softmimicgen_rope/")
        if task.startswith("d09_"):
            prefixes.add(XML + "assets/d09_prepare_coffee/")
        if task.startswith("bench320_fu006_"):
            prefixes.add(XML + "assets/bench320_fu006/")
    return tuple(prefixes)



def is_scene_resource(path):
    basename = Path(path).name.lower()
    # Source mesh folders sometimes contain the only original attribution.
    if re.match(r"(?:licen[cs]es?|copying|copyright|notices?|credits?|attributions?|authors?)(?:[._ -]|$)", basename):
        return True
    # B320 and LW verify the complete nested bundle against their own per-file
    # or directory hashes, including source meshes and exporter thumbnails.
    if path.startswith("dexjoco/dexjoco/sim/envs/usd/"):
        return True
    parts = Path(path).parts
    return (not {".thumbs", "previews", "source", "__pycache__"}.intersection(parts)
            and not path.lower().endswith((".blend", ".blend1", ".step", ".stp")))


def manifest_archive(manifest_path, manifest):
    """AS019 and FU001 validate their conversion input during scene construction."""
    provenance = manifest.get("provenance", {})
    source_dir = Path(manifest_path).parent / "source"
    if "archive_path" in provenance:
        archive = Path(provenance["archive_path"])
    elif "archive_name" in provenance:
        archive = source_dir / provenance["archive_name"]
    else:
        return None
    digest = provenance.get("archive_sha256", "")
    if ".." in archive.parts or not archive.is_relative_to(source_dir) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(f"Invalid conversion archive in {manifest_path}")
    return archive.as_posix(), digest

def xml_closure(repo, entries, tasks, parsed):
    """Resolve MJCF references in the selected scene and the source robot templates."""
    # Every recording includes the B03 transition fingerprint, even for A01 and C05.
    scenes = sorted(set(tasks) | {B03})
    pending = []
    for task in scenes:
        name = task_scene(repo, entries, task)
        if XML + name not in entries:
            raise ValueError(f"Missing source scene {name} for {task}")
        pending.extend((XML + name, XML + name.replace("_wuji1.xml", "_wuji2.xml")))
        if task == "ycb10_marker_finger_gait":
            # The reset chooses the marker size from the recorded seed. The
            # small model is loaded by the scene code outside the MJCF include tree.
            pending.append(XML + "ycb10_small_marker_finger_gait_objects.xml")
    pending.extend(XML + f"rokae_wuji{hand}_{part}.xml"
                   for hand in (1, 2) for part in ("left", "right", "bimanual"))
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in entries:
            continue
        seen.add(name)
        suffix = Path(name).suffix.lower()
        if suffix not in {".xml", ".obj", ".mtl"}:
            continue
        oid = entries[name][1]
        if oid not in parsed:
            data = git(repo, "cat-file", "blob", oid)
            if suffix == ".xml":
                root = ET.fromstring(data)
                compiler = root.find("compiler")
                options = compiler.attrib if compiler is not None else {}
                base = options.get("assetdir", "")
                dirs = {"include": "", "mesh": options.get("meshdir", base),
                        "texture": options.get("texturedir", base)}
                parsed[oid] = tuple(posixpath.join(dirs.get(n.tag, base), n.attrib["file"])
                                    for n in root.iter() if "file" in n.attrib)
            elif suffix == ".obj":
                parsed[oid] = tuple(m.decode() for m in re.findall(rb"(?m)^mtllib[ \t]+([^\r\n]+)", data))
            else:
                parsed[oid] = tuple(m.split()[-1].decode() for m in
                                    re.findall(rb"(?im)^map_[^\r\n]+", data))
        for ref in parsed[oid]:
            # Root scenes use package-relative files while nested object models also use local paths.
            candidates = (posixpath.join(posixpath.dirname(name), ref), XML + ref)
            for candidate in candidates:
                normalized = posixpath.normpath(candidate)
                if normalized in entries:
                    pending.append(normalized)
                    break
    return seen


def put(archive, name, data):
    info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=1)


def build(repo, lfs, output, selected_revisions=None):
    public = Path(__file__).resolve().parents[2]
    notices = {f"notices/HandsOn/{p}": git(public, "show", "HEAD:" + p) for p in PUBLIC_NOTICES}
    asset_notice = "docs/newton-wuji2-physics-assets.md"
    notices["notices/HandsOn/" + asset_notice] = (public / asset_notice).read_bytes()
    modules = json.loads(Path(__file__).with_name("physics_runtime_modules.json").read_text())
    parsed, blobs, objects, revisions = {}, {}, set(), {}
    with ZipFile(output, "w") as archive:
        def add(data):
            digest = hashlib.sha256(data).hexdigest()
            if digest not in objects:
                put(archive, "objects/" + digest, data)
                objects.add(digest)
            return digest

        notice_files = {p: [add(data), 0o644] for p, data in notices.items()}
        for commit, tasks in sorted((SUPPORTED_REVISIONS if selected_revisions is None else selected_revisions).items()):
            entries = git_tree(repo, commit)
            paths = {p for p in entries if select(p, tasks)}
            asset_roots = scene_assets(tasks)
            paths.update(p for p in entries if p.startswith(asset_roots) and is_scene_resource(p))
            archives = {}
            for path in sorted(paths):
                if path.startswith("taskdev/tasks/") and path.endswith("/asset_manifest.json"):
                    manifest = json.loads(git(repo, "cat-file", "blob", entries[path][1]))
                    conversion_input = manifest_archive(path, manifest)
                    if conversion_input:
                        source_path, expected_digest = conversion_input
                        if source_path not in entries:
                            raise ValueError(f"Missing conversion archive referenced by {path}: {source_path}")
                        archives[source_path] = expected_digest
            paths.update(archives)
            paths.update(runtime_sources(repo, commit, entries, tasks, modules, paths))
            paths.update(xml_closure(repo, entries, tasks, parsed))
            paths.update(p for p in ("dexjoco/dexjoco/runtime/nvidia_egl_vendor.json",
                                     "dexjoco/dexjoco/sim/background_catalog.json",
                                     "dexjoco/dexjoco/sim/table_material_catalog.json",
                                     "contracts/dexjoco_actual_eef52_v1.json") if p in entries)
            files = notice_files.copy()
            for name in sorted(paths):
                mode, blob = entries[name]
                if blob not in blobs:
                    data = git(repo, "cat-file", "blob", blob)
                    if data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                        pointer = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n?", data)
                        if not pointer:
                            raise ValueError(f"Invalid LFS pointer: {name}")
                        oid, size = pointer[1].decode(), int(pointer[2])
                        source = lfs / oid[:2] / oid[2:4] / oid
                        data = source.read_bytes()
                        if len(data) != size or hashlib.sha256(data).hexdigest() != oid:
                            raise ValueError(f"Damaged LFS object for {name}")
                    blobs[blob] = add(data)
                files[name] = [blobs[blob], mode]
                if name in archives and blobs[blob] != archives[name]:
                    raise ValueError(f"Conversion archive digest differs from the recorded manifest: {name}")
            driver_commit = commit if DRIVER in entries else FALLBACK_DRIVER
            texture = "scripts/newton_wuji2_box_texture.py"
            if texture not in files:
                files[texture] = [add(git(repo, "show", FALLBACK_DRIVER + ":" + texture)), 0o644]
            driver = git(repo, "show", driver_commit + ":" + DRIVER).decode()
            files["scripts/physics_replay.py"] = [add(adapt_driver(driver, commit).encode()), 0o755]
            revisions[commit] = {"tasks": tasks, "driver_source_revision": driver_commit, "files": files}
            print(f"{commit[:10]}  {len(files)} files, {len(objects)} unique objects", flush=True)
        put(archive, "index.json", json.dumps({"format": 1, "revisions": revisions}, sort_keys=True,
                                               separators=(",", ":")).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collector", type=Path, required=True)
    parser.add_argument("--lfs-objects", type=Path, help="Local Git LFS objects directory (defaults to git lfs env)")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    lfs = args.lfs_objects
    if not lfs:
        env = git(args.collector, "lfs", "env").decode().splitlines()
        lfs = Path(next(x.split("=", 1)[1] for x in env if x.startswith("LocalMediaDir=")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = args.output_dir / BUNDLE_NAME
    with tempfile.TemporaryDirectory(dir=args.output_dir) as staging:
        output = Path(staging) / BUNDLE_NAME
        build(args.collector, lfs, output)
        with output.open("rb") as stream:
            digest = stream_hash(stream)
        os.replace(output, bundle)
    bundle.with_suffix(".sha256").write_text(f"{digest}  {BUNDLE_NAME}\n")
    print(f"{digest}  {bundle}")


if __name__ == "__main__":
    main()
