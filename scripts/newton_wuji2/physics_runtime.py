"""Offline source snapshot selection for the published Newton/Wuji2 episodes."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

A01 = "a01_fruit_to_bucket"
B03 = "b03_peg_in_socket"
C05 = "c05_move_mouse_click"
SUPPORTED_REVISIONS = {
    "a437610cbb5a2146ba50d5aee65b46fd03ead0fe": (A01,),
    "00fd3685d689e587a1272cfffa3e55dcfc5cdc96": (A01,),
    "321b8db1f35e1efd01564d1f91a1b69f007010f6": (A01,),
    "6164379b8f2555f3b95a951ca402263fd7dff1ad": (A01,),
    "29ed9b63160b74a58c035ac337c1d2e6354ce8e2": (A01,),
    "68a0684824dae4af94c761a9a8566b9a3f3ac1c1": (A01, C05),
    "56eee38245ecc4da77bd2ec5bd53252681fd1883": (C05,),
    "b6c02c16536a8bba53f7fee2679bc1cf470735a4": (C05,),
    "c4e3314680004e4abec2d50737b57dccbcc59149": (B03,),
    "22bb0fa3bd0fe951b963a30505e11556656881a3": (B03,),
    "e688eaa8e92389aa3b5374964b0189f819d101d1": (B03,),
    "83f0690e78ab51036ab4d3d5436f607d4dcb9cae": (B03,),
    "ee1f1820be2a5f84b1b73bf966312e1d5fa34382": (B03,),
    "59d888e138f05b032a68ddf5279d1106b08615a0": (B03,),
    "bee46caeececf9854739bff223a319e6e7ad5b6f": (B03,),
    "17ba0f9e21f5f543b8742d4757fad688e4d4b979": (B03,),
}
BUNDLE_NAME = "handson-newton-wuji2-physics-v1.zip"
PIN = Path(__file__).with_name("physics_runtime.sha256")


def stream_hash(stream, output=None):
    checksum = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(chunk)
        if output is not None:
            output.write(chunk)
    return checksum.hexdigest()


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
                        with archive.open("objects/" + digest) as src, path.open("xb") as dst:
                            if stream_hash(src, dst) != digest:
                                raise ValueError(f"Physics runtime content mismatch for {name}")
                        path.chmod(mode)
                    os.rename(root, final)
            return final
