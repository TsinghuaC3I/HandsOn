# Recorded PhysX states and RGB-D for Wuji Hand 1

Use this path to look up object poses or reconstruct depth for a frame of
the original HandsOn LeRobot videos. Each row is the **pre-action** state.
The renderer restores the measured robot and task coordinates on every frame.
It never executes the EEF52 actions. For closed-loop command execution see
[expert replay](../../docs/expert-replay.md).

## Get the data

The [state supplement](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/physx_wuji1_states)
covers all **18,000 episodes and 6,053,555 frames** at 30 Hz. See the
[field definitions](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/blob/main/physx_wuji1_states/README.md),
[episode index](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/resolve/main/physx_wuji1_states/episodes.jsonl)
and [task list](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/blob/main/physx_wuji1_states/tasks.tsv).
No original video, label, split or LeRobot schema has changed.

Run from the repository root. For the two examples, download the following files.

```bash
python -m pip install huggingface_hub numpy
hf download Cyan666/HandsOn-Datasets --repo-type dataset --local-dir handson-data \
  --revision 92c956afaa95f2264bf8bef4740b3ebef5bec8ca \
  physx_wuji1_states/states-00077.zip physx_wuji1_states/states-00068.zip \
  physx_wuji1_states/render-inputs.zip physx_wuji1_states/manifest.json
ROOT=handson-data/physx_wuji1_states
python scripts/physx_wuji1/states.py --root "$ROOT" --episode e015401
```

For other public indices `i`, the file is `states-{i // 200:05d}.zip`.
The state reader requires only the corresponding shard and NumPy. It checks
the public index, the NPZ checksum and the time dimension. For example, to
read the tennis ball just before command 104, run this from the repository root.

```python
from scripts.physx_wuji1.states import read_episode

meta, data = read_episode("handson-data/physx_wuji1_states", "e015401")
ball = meta["rigid_body_names"].index("/World/Task/tennis_ball/tennis_ball")
if data["physx_task_rigid_body_valid"][104, ball]:
    xyz_wxyz = data["physx_task_rigid_body_state"][104, ball, :7]
    print(xyz_wxyz)
```

Body names and joint widths can change between recordings. For mechanisms,
read `physx_task_articulation_root_state` and the corresponding
`physx_task_articulation_dof_position` rows. Use the per-episode DOF name
lists and valid masks. Fixed fixtures can also appear among the bodies.
Do not treat these privileged labels as a benchmark policy input.

## Reconstruct RGB and optical-axis depth

Install the [PhysX environment](../../docs/installation.md) with Isaac Sim 5.1,
Isaac Lab 2.3.2 and the HandsOn rendering assets. Use a new output directory
and a fresh process per episode. Omit `--frames` for every recorded frame.
All outputs use the original zero-based indices, including sparse requests.

```bash
python scripts/physx_wuji1/render_rgbd.py --root "$ROOT" --episode e015401 \
  --output outputs/e015401 --frames 0 104 208
python scripts/physx_wuji1/render_rgbd.py --root "$ROOT" --episode e013673 \
  --output outputs/e013673 --frames 0 360 719
```

* Each of `front/`, `wrist_left/`, and `wrist_right/` contains paired files
  such as `000104.png` (RGB) and `000104.npy` (float32 depth in metres).
  Depth is the positive distance along the optical axis. Missing returns
  are NaN. Use `np.isfinite(depth)` for the mask. The front array is
  480 × 854 and each wrist array is 480 × 848.
* Require a completed `RENDER.json` before using the output. It records
  the public frame index, video timestamp, measured pose errors, valid
  fractions and camera-to-world matrices. The camera contract uses
  `main` for the LeRobot `front` view. Use `K_effective` and `D_effective`
  from that contract. All output camera poses include the recorded jitter.
* To unproject, undistort front pixel centres using the OpenCV pinhole
  coefficients. The wrist images are already rectified. For a normalized
  OpenCV ray `(x, y, 1)` and depth `z`, multiply the homogeneous point
  `[x*z, -y*z, -z, 1]` by `camera_to_world_opengl`.
* The process restores the recorded room profile and mounts the wrist
  cameras on the recorded palms. Each role uses its original jitter,
  32 samples per pixel and the historical shared wrist visibility mask.
  Depth and RGB come from the same render product before switching views.
  This path leaves the Newton renderers and the expert command runner unchanged.

## Check alignment against the original videos

The [example ZIP](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/resolve/92c956afaa95f2264bf8bef4740b3ebef5bec8ca/physx_wuji1_states/rgbd-examples.zip)
contains the two sets of sampled frames, depth maps, calibration and comparison
results. To compare your own render, use the original video files. For example,

```bash
hf download Cyan666/HandsOn-Datasets --repo-type dataset --local-dir handson-data \
  --include "videos/chunk-015/observation.images.*/episode_015401.mp4"
python -m pip install av Pillow
python scripts/physx_wuji1/compare_rgb.py --dataset handson-data --output outputs/e015401
```

The checker verifies the SHA-256, frame rate, timestamps, dimensions and
decoded length of each original MP4. It reports the same-index RGB mean
absolute error (`mae`, 0–255 levels), the closest frame within ±4 frames
(`best`), the valid depth fraction and depth percentiles 5/50/95 in metres.
Similar neighbouring frames can exchange ranks. Do not use `best` to shift
the state timeline.

## Validation and limits

The public archive identities, frame counts and array round trips were
checked for all 18,000 recordings. The CPU reader covers 17,400 episodes
mapped to the 50 Core tasks, plus 500 historical chess and 100 historical
microwave subtask episodes without a current Core scene. Those 600 are
state-only. The GPU renderer requires compatible named scene entities and
calibration. It stops on incompatible layouts or failed pose readback.
A mapping to a current task does not certify every historical asset version.

The following RTX 5090 spot checks compare reconstructed RGB with the
checksummed original videos. Values are mean absolute RGB errors averaged
over the indicated frames. The last three rows cover all three drawer
assemblies, selected using the source commit in the provenance catalog.

| Episode | Task | Frames | Front | Left wrist | Right wrist |
| --- | --- | --- | ---: | ---: | ---: |
| e015401 | T34 | 0, 104, 208 | 4.38 | 6.91 | 6.15 |
| e013673 | T06 | 0, 360, 719 | 4.06 | 6.19 | 5.57 |
| e000000 | T18 | 0, 12 | 4.61 | 6.48 | 5.75 |
| e005000 | T05 | 0, 12 | 3.63 | 3.90 | 6.33 |
| e008400 | T16 | 0, 12 | 3.58 | 7.25 | 6.70 |
| e015100 | T17 | 0, 12 | 5.76 | 8.36 | 8.25 |
| e005300 | T15 | 0, 12 | 4.16 | 6.03 | 5.59 |
| e005309 | T15 | 0, 12 | 10.95 | 14.84 | 19.81 |
| e005312 | T15 | 0, 12 | 10.94 | 17.89 | 18.94 |

These nine episodes cover seven Core tasks and 60 sampled camera frames.
Every sampled depth map had at least 99.94% finite positive values.
For the two examples, 16 of 18 comparisons ranked the matching video
frame first. At T34 left-wrist frames 0 and 104 a neighbouring frame
scored slightly better (under 0.1 level difference). The recorded left
palm pose and joint positions were identical at each of those pairs.
Back-projecting the front depth gave dominant tabletop heights near
0.890 m (T34) and 0.850 m (T06). The two large drawer scenes show more
pronounced brightness differences. Check the reconstructed RGB before
using depth with the archived MP4, especially for pixel-sensitive work.
The measurements do not establish pixel identity or absolute depth
accuracy across the dataset. No full-corpus depth export is included.
