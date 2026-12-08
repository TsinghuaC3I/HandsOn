"""Offline source snapshot selection for the published Newton/Wuji2 episodes."""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

A01 = "a01_fruit_to_bucket"
B03 = "b03_peg_in_socket"
C05 = "c05_move_mouse_click"
COLLECTION = json.loads(Path(__file__).with_name("physics_collection.json").read_text(encoding="utf-8"))
SUPPORTED_REVISIONS = {commit: tuple(tasks) for commit, tasks in COLLECTION["revisions"].items()}
BUNDLE_NAME = "handson-newton-wuji2-physics-v1.zip"
PIN = Path(__file__).with_name("physics_runtime.sha256")


def stream_hash(stream, output=None):
    checksum = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(chunk)
        if output is not None:
            output.write(chunk)
    return checksum.hexdigest()


def writable_checkout(snapshot: Path, destination: Path) -> Path:
    """Give the simulator private inodes with ordinary Git worktree permissions."""
    def copy_file(src, dst):
        # Use a copy-on-write clone when the cache filesystem supports it.
        try:
            with open(src, "rb") as source, open(dst, "xb") as target:
                fcntl.ioctl(target.fileno(), getattr(fcntl, "FICLONE", 0x40049409), source.fileno())
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL,
                                   errno.ENOSYS, errno.EPERM):
                raise
            shutil.copyfile(src, dst)
        os.chmod(dst, 0o755 if os.stat(src).st_mode & 0o111 else 0o644)

    return Path(shutil.copytree(snapshot, destination, copy_function=copy_file))


def link_object(archive, parent, staging, path, digest, mode):
    """Share immutable archive contents across revisions without copying large meshes."""
    store = parent / "objects" / digest[:2]
    store.mkdir(parents=True, exist_ok=True)
    # Identical bytes can be installed with different executable bits.
    access = mode & ~0o222
    shared = store / f"{digest}.{access:o}"
    if not shared.exists():
        candidate = Path(staging) / "incoming-object"
        with archive.open("objects/" + digest) as src, candidate.open("xb") as dst:
            if stream_hash(src, dst) != digest:
                raise ValueError(f"Physics runtime content mismatch for {path.name}")
        candidate.chmod(access)
        try:
            os.link(candidate, shared)
        except FileExistsError:
            pass  # A concurrent revision published the same verified object.
        finally:
            candidate.unlink()
    # A user may have modified an older snapshot sharing this inode.
    if shared.is_symlink() or not shared.is_file() or (shared.stat().st_mode & 0o777) != access:
        raise ValueError(f"Damaged shared physics object: {digest}")
    with shared.open("rb") as existing:
        if stream_hash(existing) != digest:
            raise ValueError(f"Modified shared physics object: {digest}")
    os.link(shared, path)


def materialize(bundle: Path, commit: str, cache_dir: Path) -> Path:
    """Verify the trusted release digest and atomically expand the recorded revision."""
    if commit not in SUPPORTED_REVISIONS:
        raise ValueError(f"Unsupported source revision {commit!r}")
    pin_fields = PIN.read_text().split()
    if not pin_fields or not re.fullmatch("[0-9a-f]{64}", pin_fields[0]):
        raise ValueError(f"Invalid SHA256 in {PIN}")
    expected = pin_fields[0]
    with Path(bundle).open("rb") as raw:
        if stream_hash(raw) != expected:
            raise ValueError(f"Physics runtime SHA256 mismatch for {bundle}")
        with ZipFile(raw) as archive:
            index = json.loads(archive.read("index.json"))
            revision = index["revisions"][commit]
            if index["format"] != 1 or tuple(revision["tasks"]) != SUPPORTED_REVISIONS[commit]:
                raise ValueError(f"Incompatible physics runtime index for {commit}")
            files = revision["files"]
            parent = Path(cache_dir).resolve() / expected
            parent.mkdir(parents=True, exist_ok=True)
            final = parent / commit
            with (parent / (commit + ".lock")).open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                if final.is_symlink():
                    raise ValueError(f"Unexpected link at {final}. Use a fresh --cache.")
                if final.exists():
                    # An unlisted Python module or bytecode file could shadow the snapshot.
                    for path in final.rglob("*"):
                        if path.is_symlink() or (not path.is_dir() and path.relative_to(final).as_posix() not in files):
                            raise ValueError(f"Unexpected file in physics cache: {path}. Use a fresh --cache.")
                    for name, (digest, _mode) in files.items():
                        path = final / name
                        if path.is_symlink() or not path.is_file():
                            raise ValueError(f"Damaged physics cache at {path}. Use a fresh --cache.")
                        with path.open("rb") as f:
                            if stream_hash(f) != digest:
                                raise ValueError(f"Modified physics cache at {path}. Use a fresh --cache.")
                    return final
                with tempfile.TemporaryDirectory(dir=parent) as staging:
                    root = Path(staging) / "snapshot"
                    root.mkdir()
                    for name, (digest, mode) in files.items():
                        parts = PurePosixPath(name)
                        if parts.is_absolute() or ".." in parts.parts or mode not in (0o644, 0o755):
                            raise ValueError(f"Invalid physics runtime path or mode: {name!r}")
                        if not re.fullmatch("[0-9a-f]{64}", digest):
                            raise ValueError(f"Invalid object digest for {name!r}")
                        path = root / parts
                        path.parent.mkdir(parents=True, exist_ok=True)
                        link_object(archive, parent, staging, path, digest, mode)
                    os.rename(root, final)
            return final
