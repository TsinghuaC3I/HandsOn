# ROKAE AR5 and Sharpa Wave W02 visual replay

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
* Supply the **collection** XML directory for W02 revision
  `MZ-POC2-20260817-URDF-v5`. It must contain `rokae_sharpa_left.xml`,
  `rokae_sharpa_right.xml`, `sharpa_w02/source.json` and both sides of
  `sharpa_w02/meshes/`. The script checks the two XML files, source manifest
  and all 54 mesh hashes. Those files are separate inputs and are not bundled
  with this script. The collection model uses a mirrored left hand.

```bash
hf download Cyan666/HandsOn-Datasets newton_wuji2/renderer/replay-runtime.tar \
  --repo-type dataset --local-dir ./downloads
archive=downloads/newton_wuji2/renderer/replay-runtime.tar
echo "2a7908dcb2c5984ad4c253141545e48ebf49f137a6c17a1f3d9071e3a3dad33b  $archive" | sha256sum -c - &&
  mkdir ./replay-runtime && tar xf "$archive" -C ./replay-runtime &&
  python scripts/newton_wuji2/prepare_runtime.py ./replay-runtime
```

## Render

From the repository root, set `ISAAC_LAB_DIR` to the Isaac Lab checkout,
`W02_XML_DIR` to the collection XML directory and `EPISODE` to one episode.

```bash
python scripts/newton_sharpa_w02/render_episode.py \
  --episode "$EPISODE" --xml-dir "$W02_XML_DIR" \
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
The mesh coverage test requires `W02_XML_DIR`.

```bash
python -m unittest discover -s scripts/newton_sharpa_w02 -p 'test_*.py' -v
```
