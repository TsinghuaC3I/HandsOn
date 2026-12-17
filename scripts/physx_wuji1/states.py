"""Read one original HandsOn PhysX/Wuji1 recording using only NumPy."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np


def episode_index(name):
    if not re.fullmatch(r"e[0-9]{6}", name) or int(name[1:]) >= 18000:
        raise ValueError("Expected e000000 through e017999")
    return int(name[1:])


def read_episode(root, name):
    """root is the physx_wuji1_states directory. Never extract ZIP members to disk."""
    index = episode_index(name)
    with zipfile.ZipFile(Path(root) / f"states-{index // 200:05d}.zip") as z:
        meta = json.loads(z.read(name + ".json"))
        data = z.read(name + ".npz")
    if meta["episode_index"] != index or hashlib.sha256(data).hexdigest() != meta["npz_sha256"]:
        raise ValueError(f"Episode identity or checksum mismatch for {name}")
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        states = dict(arrays)
    if not states or any(v.shape[0] != meta["frames"] for v in states.values()):
        raise ValueError(f"Unexpected time axis for {name}")
    return meta, states


def read_render_inputs(root, meta):
    name = f"e{meta['episode_index']:06d}.json"
    with zipfile.ZipFile(Path(root) / "render-inputs.zip") as z:
        render = json.loads(z.read(name))
    for key in ("episode_index", "source_task", "render_metadata_sha256"):
        if render[key] != meta[key]:
            raise ValueError(f"Render input mismatch for {name}, field {key}")
    return render


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--episode", required=True)
    args = parser.parse_args()
    info, arrays = read_episode(args.root, args.episode)
    print(json.dumps(info, indent=2))
    for key, array in arrays.items():
        print(key, array.shape, array.dtype)
