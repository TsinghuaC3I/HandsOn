# Newton three-view visual replay

Use the [Wuji Hand 2 entry](../../docs/newton-wuji2-dataset.md#render-the-three-camera-videos)
or the [Sharpa Wave W02 entry](../newton_sharpa_w02/README.md#render).
Both require a full HandsOn checkout, the checked visual runtime and
Isaac Sim 5.1 with Isaac Lab 2.3.2. W02 also requires the separately
licensed hand meshes. The default camera outputs are identical in size.

| Stream | Frame size | Rate | ISO | Wrist hardware hidden |
| --- | --- | --- | --- | --- |
| Main | 854×480 | 30 fps | 260 | None |
| Left wrist | 848×480 | 30 fps | 690 | Left only |
| Right wrist | 848×480 | 30 fps | 590 | Right only |

## How replay works

1. Read the recorded task key, seeds and pre-action state from the episode.
   Resolve the key against the current HandsOn Core registry. Build that
   task's native scene in a fresh process. The archived V16 registry is
   only used by the explicit Wuji2 legacy option.
2. Restore rigid transforms and articulation coordinates by name and check
   their readback. Use the official room, station, materials, camera models
   and split exposure passes. No policy or physics rollout runs between
   recorded frames. The resulting images cannot certify a task outcome.
3. Drive the two seven-axis arms from their recorded joints. Replace the
   template hands before capture. Wuji2 uses the pinned MJCF, per-joint
   knit deformation and v14 surfaces. W02 uses the recorded world transforms
   and the checked W02 meshes. The appearance pass compares physics and
   contact signatures before and after replacement.
4. Check wrist mounts against the corresponding recorded or reconstructed
   pose. Each lens follows the same frame's palm. Export effective intrinsics
   and distortion in `camera_info.json` and per-frame transforms in
   `RENDER.json`. Video runs decode each temporary stream before publishing
   the final filenames and completion receipt.

## Verification scope

[coverage.csv](coverage.csv) contains one public source ZIP digest for each
of 50 tasks and each hand. To repeat a check, locate the digest in the
dataset index and pass `--frames 0 12` to the corresponding entry. Use
a fresh output directory per run. These checks sampled 600 RGB images
on RTX 5090 GPUs at 32 samples per pixel. The table records pose errors,
minimum mean RGB intensity on a 0–255 scale and distinct image counts.
The checks cover 100 source episodes across the two 10,000-episode releases.
They do not establish complete video coverage of either dataset.

T22 uses an InteractiveScene with a moving screwdriver. Its recorded
wrist lens centres can start inside the tabletop. The source pose is
preserved. In the sampled first frame, both Wuji2 wrists and the left
W02 wrist have mean brightness below 2. We also rendered the complete
T22 samples and decoded all six videos. Each Wuji2 stream contains 66
frames and each W02 stream contains 77 frames. Only frame 0 in those
three wrist streams was below the threshold. The cameras recover at frame 1.
The renderer reports `dark_views` and the table-local coordinates and
bounds in `table_occlusions`. A solid black wrist frame is accepted only
when the camera centre falls inside the T22 table mesh bounds. Missing
sensor data, unexplained constant frames and fully dark streams fail.
Inspect these fields before using wrist images for training.

Run the CPU checks in the simulator environment.

```bash
export PYTHONPATH="$PWD/handson:${PYTHONPATH:-}"
python -m unittest discover -s scripts/newton_render -p test_render_contract.py
python -m unittest discover -s scripts/newton_sharpa_w02 -p test_render.py
python -m unittest discover -s scripts/newton_wuji2 -p test_release.py
```

Set `W02_XML_DIR` to the collection XML directory to include the two
mesh parity checks.
