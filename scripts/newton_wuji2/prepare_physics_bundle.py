"""Reconstruct the pinned replay ZIP from the public checkout and the bundled supplement."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from build_physics_runtime import put
from physics_runtime import BUNDLE_NAME, PIN, stream_hash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DELIVERY = HERE / "physics_bundle"
HEX256 = re.compile(r"[0-9a-f]{64}")


def supplement_name(part: int) -> str:
    return "supplement.zip" if part == 1 else f"supplement-{part:02d}.zip"


def public_file(root: Path, revision: str, name: str, expected: str) -> bytes:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid public file path: {name}")
    local = root / path
    if local.is_file() and local.resolve().is_relative_to(root):
        data = local.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            return data
    # Supports modified files and sparse checkouts. A partial clone may need
    # its configured Git remote to supply a missing public blob.
    result = subprocess.run(["git", "-C", str(root), "show", f"{revision}:{name}"],
                            capture_output=True)
    if result.returncode:
        raise ValueError(f"Missing public file {name}. Use a full HandsOn checkout "
                         f"containing commit {revision}.")
    return result.stdout


def prepare(destination: Path, *, root: Path = ROOT, delivery: Path = DELIVERY,
            pin: Path = PIN) -> Path:
    destination = destination.expanduser().resolve()
    fields = pin.read_text().split()
    if not fields or not HEX256.fullmatch(fields[0]):
        raise ValueError(f"Invalid SHA256 in {pin}")
    expected = fields[0]
    if destination.is_file():
        with destination.open("rb") as current:
            if stream_hash(current) == expected:
                return destination

    recipe = json.loads((delivery / "recipe.json").read_text())
    revision = recipe["public_commit"]
    if recipe["format"] != 1 or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid physics delivery recipe")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        candidate = Path(staging) / BUNDLE_NAME
        with ExitStack() as volumes, ZipFile(candidate, "w") as bundle:
            by_member = {}
            for part in range(1, recipe.get("supplement_parts", 1) + 1):
                archive = volumes.enter_context(ZipFile(delivery / supplement_name(part)))
                for member in archive.namelist():
                    if member in by_member:
                        raise ValueError(f"Duplicate supplement member: {member}")
                    by_member[member] = archive
            for digest, public_path in recipe["objects"]:
                if not HEX256.fullmatch(digest):
                    raise ValueError(f"Invalid physics object ID: {digest}")
                member = "objects/" + digest
                if public_path is None:
                    data = by_member[member].read(member)
                else:
                    data = public_file(root, revision, public_path, digest)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Physics object SHA256 mismatch: {public_path or member}")
                put(bundle, member, data)
            put(bundle, "index.json", by_member["index.json"].read("index.json"))
        with candidate.open("rb") as result:
            actual = stream_hash(result)
        if actual != expected:
            raise ValueError(f"Reconstructed physics ZIP SHA256 {actual} does not match {expected}")
        os.replace(candidate, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(BUNDLE_NAME),
                        help="destination ZIP (default: current directory)")
    args = parser.parse_args()
    try:
        print(f"Verified physics bundle: {prepare(args.output)}")
    except (BadZipFile, KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Physics bundle: {exc}\n")


if __name__ == "__main__":
    main()
