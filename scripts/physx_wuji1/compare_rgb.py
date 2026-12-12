"""Compare reconstructed RGB with matching frames of the original LeRobot MP4s."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

from states import episode_index, read_episode, read_render_inputs


def compare_report(dataset, output, window):
    report = json.loads((output / "RENDER.json").read_text())
    name = report["episode"]
    i = episode_index(name)
    root = dataset / "physx_wuji1_states"
    meta, _ = read_episode(root, name)
    source = read_render_inputs(root, meta)
    if report["source_archive_sha256"] != meta["archive_sha256"]:
        raise ValueError("The reconstruction uses a different source recording")
    requested = {row["frame_index"] for row in report["frames"]}
    if not requested or len(requested) != len(report["frames"]) or not requested <= set(range(meta["frames"])):
        raise ValueError("Invalid frame indices in RENDER.json")
    results = []
    for view in ("front", "wrist_left", "wrist_right"):
        path = (dataset / "videos" / f"chunk-{i // 1000:03d}" /
                f"observation.images.{view}" / f"episode_{i:06d}.mp4")
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["video_sha256"][view]:
            raise ValueError(f"Video checksum mismatch for {path}")
        scores = {k: {} for k in requested}
        active = deque()
        with av.open(str(path)) as video:
            if video.streams.video[0].average_rate != 30:
                raise ValueError("Expected a 30 Hz reference video")
            count = 0
            for j, frame in enumerate(video.decode(video=0)):
                if frame.pts is None or abs(float(frame.pts * frame.time_base) - j / 30) > 1e-6:
                    raise ValueError(f"Unexpected timestamp at frame {j}")
                count += 1
                while active and active[0][0] < j - window:
                    active.popleft()
                for k in range(0 if j == 0 else j + window, j + window + 1):
                    if k in requested:
                        with Image.open(output / view / f"{k:06d}.png") as im:
                            active.append((k, np.asarray(im, dtype=np.int16)))
                if active:
                    reference = frame.to_ndarray(format="rgb24")
                    for k, rgb in active:
                        if reference.shape != rgb.shape:
                            raise ValueError(f"Unexpected resolution for {view} at {k}")
                        scores[k][j] = float(np.abs(rgb - reference).mean())
            if count != meta["frames"]:
                raise ValueError(f"Decoded {count} frames for {view}, expected {meta['frames']}")
        for i_frame, values in sorted(scores.items()):
            z = np.load(output / view / f"{i_frame:06d}.npy", allow_pickle=False)
            valid = np.isfinite(z)
            if (z.dtype != np.float32 or z.shape != reference.shape[:2] or not valid.any()
                    or np.any(z[valid] <= 0) or np.isinf(z).any()):
                raise ValueError(f"Invalid depth for {view} at {i_frame}")
            results.append(dict(frame=i_frame, role=view, mae=round(values[i_frame], 4),
                                best=min(values, key=values.get), valid=round(float(valid.mean()), 5),
                                z=np.round(np.nanpercentile(z, [5, 50, 95]), 4).tolist()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Root containing videos and physx_wuji1_states")
    parser.add_argument("--output", type=Path, required=True, help="Folder containing RENDER.json")
    parser.add_argument("--window", type=int, default=4, help="Also compare up to N neighbours on either side")
    args = parser.parse_args()
    if not 0 <= args.window <= 30:
        parser.error("Expected a window from 0 to 30")
    print(json.dumps(compare_report(args.dataset, args.output, args.window), indent=2))
