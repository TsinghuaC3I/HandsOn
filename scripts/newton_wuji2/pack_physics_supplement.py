"""Split a built physics ZIP into references to public Git files and a supplement."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

from build_physics_runtime import git, git_tree, put
from prepare_physics_bundle import DELIVERY, ROOT


def pack(bundle: Path, public_commit: str, output: Path, *, root: Path = ROOT) -> None:
    revision = git(root, "rev-parse", "--verify", public_commit + "^{commit}").decode().strip()
    public_paths = {}
    for name, (_, blob) in git_tree(root, revision).items():
        public_paths.setdefault(blob, name)
    objects = []
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        with ZipFile(bundle) as original, ZipFile(stage / "supplement.zip", "w") as supplement:
            for name in original.namelist():
                data = original.read(name)
                if name == "index.json":
                    put(supplement, name, data)
                    continue
                digest = hashlib.sha256(data).hexdigest()
                if name != "objects/" + digest:
                    raise ValueError(f"Invalid input bundle member: {name}")
                header = f"blob {len(data)}\0".encode()
                oid = hashlib.sha1(header + data).hexdigest()
                path = public_paths.get(oid)
                objects.append([digest, path])
                if path is None:
                    put(supplement, name, data)
        # Keep each object on one line so changes of provenance are reviewable.
        rows = ",\n".join("    " + json.dumps(row) for row in objects)
        manifest = ('{\n  "format": 1,\n  "public_commit": ' + json.dumps(revision)
                    + ',\n  "objects": [\n' + rows + '\n  ]\n}\n')
        (stage / "recipe.json").write_text(manifest, encoding="utf-8")
        for name in ("supplement.zip", "recipe.json"):
            os.replace(stage / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--public-commit", required=True, help="public HandsOn commit to reuse")
    parser.add_argument("--output-dir", type=Path, default=DELIVERY)
    args = parser.parse_args()
    pack(args.bundle, args.public_commit, args.output_dir)


if __name__ == "__main__":
    main()
