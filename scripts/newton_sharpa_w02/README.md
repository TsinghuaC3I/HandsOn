# ROKAE AR5 and Sharpa Wave W02 demonstrations

The [raw dataset](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_sharpa_w02)
contains 10,000 Newton SolverSteel demonstrations across all 50 Core tasks,
with 5,439,036 steps at 30 Hz (50.36 hours). We selected the shortest 200
successful recordings per task from 11,001 eligible episodes, using episode
ID to break ties. Success comes from the original collection metadata.
This selection favors faster demonstrations. It has no assigned train or
validation split. The paper's PhysX/Wuji1 corpus and splits are unchanged.

## Download

Each task has eight tar shards (000–007) ordered by duration, with 25
episodes each. The full set of 400 shards is 298.67 GB. Start with the
415 MB shard containing the [T48 folding fan example](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_sharpa_w02/examples/task48).
Run from the repository root. The unpacker verifies the manifest and shard
SHA-256 hashes and requires a new destination directory.

```bash
python -m pip install huggingface_hub
hf download Cyan666/HandsOn-Datasets \
  newton_sharpa_w02/manifest.json newton_sharpa_w02/episodes.jsonl \
  newton_sharpa_w02/tasks.tsv newton_sharpa_w02/raw/task-48-part-004.tar \
  --repo-type dataset --local-dir ./downloads
python scripts/newton_sharpa_w02/unpack.py \
  downloads/newton_sharpa_w02/raw/task-48-part-004.tar ./fan-shard
export EPISODE="$PWD/fan-shard/tasks/48/p001_bimanual_folding_fan_target_angle_demo_4_2026-12-05_15-22-31_101223__newton_v1"
```

For all 10,000 episodes, use the prefix filter below. To retrieve one
task, replace the filter with e.g. `"newton_sharpa_w02/raw/task-48-*.tar"`
and download `newton_sharpa_w02/manifest.json` as well.

```bash
hf download Cyan666/HandsOn-Datasets --repo-type dataset --local-dir ./downloads \
  --include "newton_sharpa_w02/*"
```

`tasks.tsv` summarizes selection by task. Each line in `episodes.jsonl`
gives a task ID, rank, duration, step count, shard, episode path and replay
SHA-256. Each episode contains the original `replay.zarr.zip`, recording
schema, sanitized metadata and its replay assets. Use the episode's own
schema for array names and dimensions. Raw archives have no rendered RGB
streams or LeRobot split. Only the example includes videos.

## Visual replay

Render one archived 30 Hz SolverSteel episode in the current HandsOn laboratory.
The script reads the ROKAE joint positions and the 42 recorded W02 link poses
at each pre-action state. It never solves for finger angles or modifies the
source episode. These videos cannot certify a physics replay or task success.

## Inputs

Use the [HandsOn installation](../../docs/installation.md) with Isaac Sim 5.1,
Isaac Lab 2.3.2 and a Linux RTX host. Use the simulator Python for the commands
below. The reader uses Zarr 2, NumPy, SciPy, Pillow, PyAV and trimesh 4.5.1
with its graph dependencies. Keep the full HandsOn rendering and task surface
assets in the checkout.

* The episode directory must include `collection_meta.json`,
  `recording_schema.json`, `replay_manifest.json`, `replay.zarr.zip` and
  any episode-specific replay assets. A pre-rendered MP4 is insufficient.
* Use a prepared copy of the [Newton replay runtime](../../docs/newton-wuji2-dataset.md)
  for its archived task loaders and wrist flange. A fresh copy can be prepared
  once with the commands below. Use a private writable runtime and a fresh
  output directory for each job.
* Use the right-hand meshes from [Sharpa Pilot 2.0.11 for Linux](https://github.com/sharpa-robotics/sharpa-wave/releases/tag/v2.0.11)
  under the vendor's terms. The model revision is `MZ-POC2-20260817-URDF-v5`.
  The vendor meshes are separate from this repository. The preparation
  script mirrors each mesh in its local link frame and verifies all 54
  outputs against the collection model. The link transforms, colors and
  hashes in `visuals.json` are taken from the collection XMLs.
* If you already have the W02 collection XML directory, you can skip mesh
  preparation and replace `--mesh-dir ./w02-visuals` with
  `--xml-dir "$W02_XML_DIR"`. It must contain `rokae_sharpa_left.xml`,
  `rokae_sharpa_right.xml`, `sharpa_w02/source.json` and both sides of
  `sharpa_w02/meshes/`. The script checks the two XML files, source manifest
  and all 54 mesh hashes.

The Linux package contains the right-hand meshes under
`tmpFile/MZ-POC2-20260817-URDF-v5` in `resources/app.asar`. On Linux with
`dpkg-deb` and the Electron `asar` CLI available, unpack the downloaded
vendor package and prepare the meshes once.

```bash
deb=sharpa-pilot_2.0.11_amd64_linux.deb
echo "da5e9929f761b8115042eff30416367c552882b16f7a157476830d30b921e40e  $deb" | sha256sum -c - &&
  dpkg-deb -x "$deb" ./pilot &&
  asar extract "$(find ./pilot -path '*/resources/app.asar' -print -quit)" ./pilot-files
model=./pilot-files/tmpFile/MZ-POC2-20260817-URDF-v5
python scripts/newton_sharpa_w02/prepare_visuals.py \
  "$(dirname "$(find "$model" -name right_hand_C_MC.STL -print -quit)")" ./w02-visuals
```

Prepare the archived task runtime in a fresh directory.

```bash
hf download Cyan666/HandsOn-Datasets newton_wuji2/renderer/replay-runtime.tar \
  --repo-type dataset --local-dir ./downloads
archive=downloads/newton_wuji2/renderer/replay-runtime.tar
echo "2a7908dcb2c5984ad4c253141545e48ebf49f137a6c17a1f3d9071e3a3dad33b  $archive" | sha256sum -c - &&
  mkdir ./replay-runtime && tar xf "$archive" -C ./replay-runtime &&
  python scripts/newton_wuji2/prepare_runtime.py ./replay-runtime
```

## Render

From the repository root, set `ISAAC_LAB_DIR` to the Isaac Lab checkout
and use `EPISODE` from the download example.

```bash
python scripts/newton_sharpa_w02/render_episode.py \
  --episode "$EPISODE" --mesh-dir ./w02-visuals \
  --runtime ./replay-runtime --output ./renders/example
```

The default emits `main.mp4` at 854×480 and `wrist_left.mp4` and
`wrist_right.mp4` at 848×480. All three streams run at 30 fps. The current
HandsOn camera constructor sets lens distortion, focal lengths, principal
points and sensor buffers before capture. Each wrist follows its recorded
palm via the official calibration. The script uses the current task surfaces,
seeded room, station, 32 samples per pixel, per-camera exposure and
side-specific visibility. It captures sensor pixels directly. A shape
mismatch fails the job.

Use `--frames 0 1 2` to inspect zero-based frames as PNGs. Add `--reference`
in a separate output directory to compare the archived arm and flat MJCF
colours on the same W02 poses. The photo-inspired version uses a satin
white arm, silver hand shells, matte pads, metal pivots and a cyan status ring.
The wrist trim, finger-root covers and ring are visual approximations.
The official task loader creates a Wuji1 placeholder with matching ROKAE
mounts. Its hand visuals are retired before any frame is saved. The robot
appearance pass checks the USD physics and contact material signatures.

Check `RENDER.json` for completion, source hash, frame indices, camera
calibration, visibility, exposure and measured wrist-mount errors. A full
run decodes all three streams and checks frame counts before publication.
`ROBOT.json` and `APPEARANCE.json` record the robot and scene asset checks.

## Coverage

The current evaluation camera contract covers all 50 Core tasks. The
archived replay runtime is a separate dependency. Its task registry includes
39 of the 50 W02 task keys. It lacks T07, T22, T27–T29, T33–T35, T39, T41 and
T47. The renderer rejects missing tasks without substituting another scene.
The visual checks here cover T04 (pitcher), T44 (blocks) and T48 (folding
fan). Other tasks still require scene and state-restoration checks before a
dataset-wide run. T48 explicitly restores and reads back the recorded rib
joints of the native fan.

Run the reader, camera, video and mesh tests with the same Python.
The collection mesh coverage and mirror parity tests require `W02_XML_DIR`.

```bash
python -m unittest discover -s scripts/newton_sharpa_w02 -p 'test_*.py' -v
```
