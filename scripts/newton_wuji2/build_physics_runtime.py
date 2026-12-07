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
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from physics_driver_adapter import adapt_driver
from physics_runtime import A01, B03, C05, BUNDLE_NAME, SUPPORTED_REVISIONS, stream_hash

XML = "dexjoco/dexjoco/sim/envs/xmls/"
DRIVER = "scripts/newton_wuji2_physical_replay.py"
FALLBACK_DRIVER = "fa9c9275813163e745d215cf1da2e5e9627d5b98"
TASK_XML = {A01: "ycb_tasks", B03: "b03_peg_in_socket", C05: "monitor_mouse"}
SCRIPTS = {
    "scripts/run_newton_gpu_to_gpu.sh",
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


def runtime_sources(repo, commit, entries, tasks, modules):
    # The archive grants access only to code used by these replay paths. The
    # list includes eager imports of the original collector's shared scene.
    selected = set(modules["shared"])
    for task in tasks:
        selected.update(modules[task])
    paths = {"dexjoco/dexjoco/" + relative for relative in selected}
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
            paths.update(fingerprint_files)
            break
    else:
        raise ValueError(f"Missing collector physics fingerprint paths in {commit}")
    for name in tuple(paths):
        if name in entries and name.endswith(".py"):
            paths.update(str(parent / "__init__.py") for parent in Path(name).parents)
    return paths.intersection(entries)


def xml_closure(repo, entries, tasks, parsed):
    """Resolve MJCF references in the selected scene and the source robot templates."""
    # Every recording includes the B03 transition fingerprint, even for A01 and C05.
    scenes = sorted(set(tasks) | {B03})
    pending = [XML + f"arena_arm_hand_{TASK_XML[task]}_rokae_wuji{hand}.xml"
               for task in scenes for hand in (1, 2)]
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


def build(repo, lfs, output):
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
        for commit, tasks in sorted(SUPPORTED_REVISIONS.items()):
            entries = git_tree(repo, commit)
            paths = {p for p in entries if select(p, tasks)}
            paths.update(runtime_sources(repo, commit, entries, tasks, modules))
            paths.update(xml_closure(repo, entries, tasks, parsed))
            paths.update(p for p in ("dexjoco/dexjoco/runtime/nvidia_egl_vendor.json",
                                     "dexjoco/dexjoco/sim/background_catalog.json",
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
            driver_commit = commit if B03 in tasks else FALLBACK_DRIVER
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
