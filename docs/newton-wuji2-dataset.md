# Newton + Wuji Hand 2 trajectories

This release contains **10,000 complete raw trajectories: 200 from each of the
50 Core tasks**, selected from 11,678 recordings. It adds a separate
`newton_wuji2/` directory to
[HandsOn-Datasets](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_wuji2).
The existing PhysX/Wuji1 LeRobot corpus retains its own splits, videos and
normalization statistics.

The new recordings contain **7,077,577 timesteps at 30 Hz** (about 65.53 hours)
and 191,065,403,988 bytes of original files. They are **raw Zarr replay archives
with metadata and episode assets**, not a pre-rendered LeRobot dataset. Render
the three camera streams with the procedure below before using an RGB policy
training pipeline. Raw action/state layouts are specified per episode in
`recording_schema.json`; do not assume the PhysX LeRobot corpus's 52-dimensional
layout. This release does not claim 30,000 completed training videos.

## Selection and versions

Within each task, sort ascending by `collection_meta.json:duration_seconds`,
then lexicographically by the original episode ID, and retain the first 200.
Tasks with exactly 200 recordings retain every recording. No trajectory is
truncated, padded, interpolated or duplicated. The selector checks duration
against `step_count / data_fps` (within 2 microseconds) and checks the action
array header's first dimension against `step_count` for all 11,678 candidates.

All selected source metadata records `task_outcome=success`. This is the
recorded outcome, not a new physical-replay or policy-evaluation certification.
Task 09 (peg insertion) contributes 200 `nvidia_newton_cross_gpu_v2` episodes;
the remaining 49 tasks contribute 9,800 `nvidia_newton_v1` episodes. The
original markers and directory suffixes are preserved.

The release includes `selection.jsonl` (10,000 entries), `candidates.jsonl`
(11,678 entries with selection ranks), `SELECTION.json` (per-task ranges),
and `SHARDS.json` (archive sizes, SHA256s, membership and source-MD5 receipts).
The selection SHA256 is
`a9b2aa504d09fc8a26669a73cc18264d98b8f3e528cff42637c2cc113552d704`.
Short-duration selection changes the duration distribution; it is not a random
sample. No train/validation split is assigned to this addition. Split by
collection session before training, and compute normalization on that training
split only; do not reuse the PhysX corpus's statistics without checking units
and schema.

## Download

Install the Hub client in your download environment:

```bash
python -m pip install huggingface_hub
# Download and verify all 200 episodes of task 03:
python scripts/newton_wuji2/download.py --task 3 --output ./newton-wuji2
# Omit --task for all 10,000 episodes.
```

There are four uncompressed tar shards per task, 50 episodes per shard. The
inner `replay.zarr.zip` files retain their original compression and bytes.
Extraction produces `tasks/01` through `tasks/50`, preserving episode names
and all source files. During publication, every file is read through an MD5
check against the verified transfer manifest; each uploaded tar is checked
against the Hub's LFS SHA256 and byte size before its temporary copy is removed.

## Physical replay

For task 09 (peg insertion), task 14 (move and click the mouse) and task 26
(place fruit in the bucket), the public entry point runs the original Newton/Wuji2
replay driver against the episode's collector code and assets. Each run starts a fresh Newton process
with the recorded run and reset seeds. For transition `i`, it applies the
recorded `next_newton_substep_robot_joint_target[i, j]` at each valid physics
substep `j`. For fruit placement it also passes the recorded `target_label`
to the task evaluator. The measured joint and object states are used for
comparison throughout the run.

Set up the Linux RTX physics toolchain (Isaac Sim 6.0.1, Newton 1.4.0, Warp
1.15.0 and MuJoCo-Warp 3.10.0.3) from the repository root:

```bash
bash scripts/install_isaacsim_newton_runtime.sh
bash scripts/install_newton_gpu_to_gpu_overlay.sh --recorded-physics
python3 scripts/newton_wuji2/physics_toolchain.py
```

Prepare the physics bundle once from the public checkout. This command combines
existing HandsOn assets with the included historical files, verifies their SHA-256
hashes, and writes `handson-newton-wuji2-physics-v1.zip` in the current directory.
For asset sources and their licenses, see [physics runtime asset notices](newton-wuji2-physics-assets.md).

```bash
python3 scripts/newton_wuji2/prepare_physics_bundle.py
```

Pass the original episode directory produced by the dataset downloader. The enclosed
`replay.zarr.zip` can stay compressed. To replay the mouse example from issue #18,
run the following command from the same directory.

```bash
episode=./newton-wuji2/tasks/14/c05_move_mouse_click_demo_27_2026-09-24_19-58-04_492018__newton_v1
python3 scripts/newton_wuji2/replay_physics.py "$episode" \
  --bundle ./handson-newton-wuji2-physics-v1.zip \
  --report ./mouse-replay.json
```

The same command accepts the original B03 v4 and A01/C05 v3 episode layouts.
The column layout for the robot root and tool-center-point states stayed the
same across these versions. V4 reads the robot body state directly from Newton,
stores WXYZ quaternions and records world-frame linear velocity at the body
center of mass. The replay uses the recorded version to compare those fields.
A passing report requires all recorded steps, matching first success (zero-based),
reset and trajectory errors within tolerance, and zero state writes after actions
start. The report also records whether the full runtime physics configuration
matched the recording. Cross-GPU certification has additional requirements.
[Formal B03 cross-GPU certification](b03_newton_cross_gpu_replay.md)

The bundle contains replay source and assets selected from the 16 collector
commits listed in issue #18. The entry reads the SHA from the episode and
verifies the bundle checksum before loading the corresponding files. An episode
marked as collected from a modified working tree stops by default. Use
`--allow-dirty-source` to compare it with the clean commit. The JSON report
labels that result as a diagnostic comparison. An existing installation can
be selected with `--toolchain`, `--lab` and `--overlay`. The toolchain check
validates the packages, Lab commit and the recorded solver patch before replay.

### Verified issue #18 examples

Each linked JSON report comes from the command above run in a separate process
on an RTX 4090 (driver 580.196.07), with the recorded capture mode and zero
extra hold steps. We used a preinstalled Isaac Sim 6.0.1 SDK, pinned Isaac Lab
at `ffff603eafc6b74264a5261cc0183d6a65390d78`, and rebuilt the recorded
solver overlay from public wheels. The simulator had no network access or
access to a collector checkout. Each example started with an empty scene-asset
cache and the original `replay.zarr.zip` from the
[pinned dataset revision](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/7e19e2675464ebff9742923b20267e5af5ad645e/newton_wuji2).

| Public example | Schema | Executed steps | First success (recorded / replayed) | Report |
| --- | ---: | ---: | ---: | --- |
| t09 peg insertion, demo 5 | 4 | 336 | 335 / 335 | [B03](newton-wuji2-physics-reports/t09.json) |
| t14 mouse click, demo 27 | 3 | 96 | 95 / 95 | [C05](newton-wuji2-physics-reports/t14.json) |
| t26 fruit in bucket, demo 1 (pear) | 3 | 134 | 133 / 133 | [A01](newton-wuji2-physics-reports/t26.json) |

All three had zero trajectory state writes and zero maximum joint-velocity
and task-body position errors. For B03, the canonical task MJCF and its 37
referenced assets matched the recording. C05 matched the full recorded physics
configuration. A01 differed in its NumPy
version, and B03 differed in NumPy and its generated USD cache hashes. The
reports expose these differences through `physics_config_match`. The same-GPU-model
results cover the three named episodes. The published archives for the 600
episodes in these three tasks contain no cross-GPU acceptance reports.

## Render the three camera videos

Use Linux, an NVIDIA RTX GPU, **Isaac Sim 5.1** and **Isaac Lab 2.3.2**. The
acceptance sample was rendered on an RTX 5090. Install the simulator following
[installation](installation.md), and use its Python executable below. Accept
NVIDIA's EULA according to your installation. This is offline recorded-state
visual replay: it reads Newton observations/actions and restores recorded
poses to render them. It does not rerun Newton dynamics to certify success.

```bash
export ISAAC_LAB_DIR=/path/to/IsaacLab-v2.3.2
export OMNI_KIT_ACCEPT_EULA=YES
python scripts/newton_wuji2/render_episode.py \
  --episode ./newton-wuji2/tasks/03/EPISODE_DIRECTORY \
  --output ./renders/EPISODE_DIRECTORY \
  --runtime ./newton-wuji2-render-runtime \
  --python /path/to/isaacsim-python \
  --isaac-lab "$ISAAC_LAB_DIR"
```

Replace `EPISODE_DIRECTORY` with a downloaded episode directory. The entry
downloads the SHA256-pinned replay runtime and native task assets from
`newton_wuji2/renderer/replay-runtime.tar`; alternatively pass
`--runtime-archive /path/to/replay-runtime.tar` for an offline installation.
The source archive SHA256 is
`2a7908dcb2c5984ad4c253141545e48ebf49f137a6c17a1f3d9071e3a3dad33b`.
The archive includes the legacy collection task names and their compatible
replay implementation. These names differ from the public evaluator's `t01`
through `t50` names; the entry reads the correct source task from metadata.
GitHub's `scripts/newton_wuji2/visuals/` provides the released appearance code.

The preparation step relocates texture/MDL paths and records the resulting
hashes in `PORTABLE_RUNTIME.json`. It requires the exact validated
`OmniSurface.mdl` hash, changes no geometry or numeric material parameters,
and never edits the input episode. `HANDSON_OMNISURFACE_MDL` may point to the
installed Kit shader when its standard location cannot be discovered.

The renderer uses the acceptance sample's **V16 scene, 128 samples per pixel,
path tracing, OptiX denoising and separate head/wrist visibility groups**.
The main camera produces **640×640** frames; the left and right wrist cameras
each produce **848×480**, all at **30 fps**. These are this replay profile's
dimensions, distinct from the 854×480 front stream in the PhysX paper corpus.
V16 camera calibration, exposures, lighting and native task objects are
preserved. The only appearance replacement is the Wuji2 hand/wrist surface.

Wuji2 v14 uses ten continuous knitted finger covers spanning 30 articulated
joints, closed finger roots, a soft fabric shading response, photo-informed
palm textures, distal wear/metal details and wrist housings. Cloth vertices
follow measured native link poses. This is a visual deformation model, not
a cloth dynamics solver. The adapter rejects changes to physical schemas,
collision geometry or effective contact materials. Folds and wear are
estimated from reference photographs; exact photographic equivalence is not
claimed.

Outputs are `videos/main.mp4`, `videos/wrist_left.mp4`,
`videos/wrist_right.mp4`, camera poses/calibration, appearance receipts,
`deferred_arm_replay_status.json` and atomic `frame_checkpoints/`.
Rerun the same command to resume an interrupted output: source, state/action
arrays, appearance, sampling and checkpoint code hashes must match, and saved
frames must form a contiguous sequence. The writer encodes only after complete
frame coverage. Preserve the checkpoint directory until video validation passes.
Use a separate runtime directory per concurrent worker while preparing it;
never run two workers on the same output directory.

`--max-frames 3` creates a diagnostic only; omit it for the whole trajectory.
Do not publish such a diagnostic as a complete training video. Before training,
verify every stream's decode, FPS, dimensions and exact source-frame count.
Record severe wrist occlusions rather than changing camera poses or fabricating
frames. The 296-frame acceptance trajectory has two very dark right-wrist frames
at source indices 114/115 because of occlusion; they are preserved.

If the container reports missing OptiX denoiser weights, install the weights
matching its NVIDIA driver through the official NVIDIA package. Do not silently
disable denoising and label the output as this validated profile. The cloud
acceptance environment used driver 570.153.02 and its matching `nvoptix.bin`.

## Maintainer commands

To rebuild the physics bundle from a collector clone containing the historical
Git objects and their LFS data, run the following command in the public checkout.
The exporter writes the ZIP and its SHA256 receipt to the output directory.
Regenerate the public supplement against the same HandsOn base commit. The
replay entry verifies the digest in `scripts/newton_wuji2/physics_runtime.sha256`.

```bash
python3 scripts/newton_wuji2/build_physics_runtime.py \
  --collector /path/to/collector --output-dir ./dist
python3 scripts/newton_wuji2/pack_physics_supplement.py \
  --bundle ./dist/handson-newton-wuji2-physics-v1.zip \
  --public-commit d78ebd8b8a0dd25b6f530415213a843a451ecf85
```

```bash
python scripts/newton_wuji2/select_shortest.py \
  --source /path/to/newton_wuji2_50_20261106 \
  --output /path/to/release/package/newton_wuji2
python scripts/newton_wuji2/publish_dataset.py \
  --source /path/to/newton_wuji2_50_20261106 --release /path/to/release
```

The uploader uses the existing Hugging Face login or `HF_TOKEN`, bounded
temporary storage and resumable per-shard receipts. It changes only the new
release prefix. The dataset card/timeline must announce completion only after
all 200 shards and their membership have been independently verified on the Hub.
