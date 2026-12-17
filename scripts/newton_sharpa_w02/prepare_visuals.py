"""Prepare the rendering meshes from the user's right-hand Sharpa Pilot model."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from recording import digest, hand_links, SIDES


def manifest():
    return json.loads(Path(__file__).with_name("visuals.json").read_text())


def prepared_sources(folder):
    links = set()
    for item in manifest():
        path = folder / item["file"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"Unexpected W02 visual mesh {path}")
        links.add(item["link"])
        yield item["link"], item, path
    if links != {link for side in SIDES for link in hand_links(side)}:
        raise ValueError("Incomplete W02 link coverage")


def mirrored(src):
    """Reflect in each link's local frame, preserving the recording's binary STL layout."""
    data = bytearray(src.read_bytes())
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + count * 50:
        raise ValueError(f"Expected binary STL {src}")
    data[:80] = ("mirror of " + src.name).encode().ljust(80, b" ")
    faces = np.ndarray((count, 4, 3), dtype="<f4", buffer=data, offset=84, strides=(50, 12, 4))
    # Palm and phalanges have different local axes. Reverse winding after reflection.
    faces[:, :, 1 if src.name == "right_hand_C_MC.STL" else 2] *= -1
    faces[:, [2, 3]] = faces[:, [3, 2]]
    faces[faces == 0] = 0  # Canonicalize signed zeros before computing normals.
    v = faces[:, 1:].astype(np.float64)
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    faces[:, 0] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return data


def prepare(source, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "meshes"
        stage.mkdir()
        for item in manifest():
            name = item["file"]
            if not name.startswith("right_"):
                continue
            src = source / name
            if not src.is_file() or digest(src) != item["sha256"]:
                raise ValueError(f"Missing or incompatible right-hand mesh {src}")
            shutil.copyfile(src, stage / name)
            (stage / name.replace("right_", "left_", 1)).write_bytes(mirrored(src))
        if len(list(prepared_sources(stage))) != 54:
            raise ValueError("Expected 54 verified W02 meshes")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the 27 right_*.STL files")
    parser.add_argument("output", type=Path, help="New directory for both sets of visuals")
    args = parser.parse_args()
    prepare(args.source, args.output)
