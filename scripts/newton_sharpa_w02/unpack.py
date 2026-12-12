"""Verify one downloaded W02 shard and extract its 25 episodes into a fresh directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

MANIFEST_SHA256 = "541f9957df51c412d586f9d90c00bf37de7bd3d941119377348ff5553b948b1c"


def sha256(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1024 * 1024), b""):
        h.update(b)
    return h.hexdigest()


def unpack(shard, output):
    if output.exists():
        raise FileExistsError(output)
    manifest = shard.parent.parent / "manifest.json"
    with manifest.open("rb") as f:
        if sha256(f) != MANIFEST_SHA256:
            raise ValueError("Expected the HandsOn W02 v1 manifest")
        f.seek(0)
        doc = json.load(f)
    entry = next((s for s in doc["shards"] if s["path"] == f"raw/{shard.name}"), None)
    if entry is None:
        raise ValueError(f"Unknown W02 shard {shard.name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with shard.open("rb") as src, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if sha256(src) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {shard.name}")
        src.seek(0)
        stage = Path(tmp) / "episodes"
        with tarfile.open(fileobj=src, mode="r:") as archive:
            for member in archive:
                path = Path(member.name)
                if (not member.isfile() or ".." in path.parts or len(path.parts) < 4
                        or path.parts[:2] != ("tasks", entry["task_id"])):
                    raise ValueError(f"Unexpected archive member {member.name}")
                dest = stage / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as data, dest.open("xb") as out:
                    shutil.copyfileobj(data, out)
        if len(list(stage.glob("tasks/*/*/replay.zarr.zip"))) != entry["episodes"]:
            raise ValueError("Incomplete episode set")
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path, help="Downloaded raw/task-XX-part-YYY.tar")
    p.add_argument("output", type=Path, help="New directory for extracted episodes")
    a = p.parse_args()
    unpack(a.shard, a.output)
