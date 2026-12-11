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

Use the same physical replay command for all 50 tasks. It reads the task name,
scene revision, schema and recorded target from the episode. The
[collection index](../scripts/newton_wuji2/physics_collection.json) lists the
collector revisions and episode counts for each task. Each run starts a fresh Newton process
with the recorded run and reset seeds. Of the 10,000 recordings, 9,477 started
from a rebuilt scene. For 2,319 of these, the collector rebuilds the scene on
the first external reset. For the other 7,158, the collector reuses its startup
scene on the first reset. Replay performs one preliminary reset for 7,060 of
these episodes and two for the 98 slim-object handover episodes that need
an additional scene rebuild to select the recorded pen model. The remaining 523 recordings use the
initial scene. The report records the collector's reset behavior in
`collector_scene_reset_behavior`, the preliminary reset count in
`prior_resets_requested`, and the observed source and replay scene generations
in `scene_generation`. For transition `i`, it applies the
recorded `next_newton_substep_robot_joint_target[i, j]` at each valid physics
substep `j`. Tasks with a recorded `target_label` pass it to reset so the
evaluator checks the original goal. The screwdriver handover task also uses
the recorded operator hand command and live contact to compute the task's
grasp force during each substep. The laptop opening task reads the recorded
wrist command and live display contact to control the hinge brake and spring.
Its robot uses the same recorded substep joint targets as the other tasks.
For the micropipette box and folding ruler tasks, the collector first settles
the freshly reset scene and accepts its measured starting state before action
zero. The report includes the number of physics steps spent settling and the
observed stable interval in `native_stable_recording_origin`.
The measured joint and object states are
used for comparison throughout the run.

Set up the Linux RTX physics toolchain (Isaac Sim 6.0.1, Newton 1.4.0, Warp
1.15.0 and MuJoCo-Warp 3.10.0.3) from the repository root:

```bash
bash scripts/install_isaacsim_newton_runtime.sh
bash scripts/install_newton_gpu_to_gpu_overlay.sh --recorded-physics
python3 scripts/newton_wuji2/physics_toolchain.py
```

Prepare the physics bundle once from the public checkout. This command combines
1,788 existing public files with the historical content in five included supplement
volumes, verifies their SHA-256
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

To replay another task, pass its extracted episode directory. Add
`--render-dir ./physics-videos` to save the three camera views from the
simulated trajectory. The command accepts the release's v3 and v4 layouts.
The column layout for the robot root and tool-center-point states stayed the
same across these versions. V4 reads the robot body state directly from Newton,
stores WXYZ quaternions and records world-frame linear velocity at the body
center of mass. The replay uses the recorded version to compare those fields.
A passing report requires all recorded steps, matching first success (zero-based),
reset and trajectory errors within tolerance, and zero state writes after actions
start. The report also records whether the full runtime physics configuration
matched the recording. Cross-GPU certification has additional requirements.
[Formal B03 cross-GPU certification](b03_newton_cross_gpu_replay.md)

For task 20 (slim-object handover), each rebuild switches to the other of two
pen models. The collector's initial seeded choice and the recorded scene
generation reproduced the model selection for all 200 manifests. Each run
compares the model and index from the final scene with the recording and
reports `recorded_pen`, `replay_pen` and `pen_selection_match`.

The salt-and-pepper placement task (t30) also loads the kitchen background used
by the laptop task. Its six collector revisions reference the original USD
scene, conversion manifest, textures and asset notices. On an RTX 4090, the
fixed public sample ran all 151 transitions and matched first success at 150.

For task 33, the original collector selects the pen's size from the episode
seed. We checked the 51 recordings from the two collector versions with this
selector. It chose the recorded size for all of them, including 12 small pens.
The generated small-pen MJCF resolved all 23 meshes and its texture from the bundle.

The bundle contains the replay source and assets for the indexed task and
collector revision pairs. Across the release there are 125 revisions and
331 task/revision combinations. Of the 10,000 episodes, 5,259 use schema v3
and 4,741 use v4. The entry reads the SHA from the episode and
verifies the bundle checksum before loading the corresponding files. An episode
marked as collected from a modified working tree stops by default (593 episodes). Use
`--allow-dirty-source` to compare it with the clean commit. The JSON report
labels that result as a diagnostic comparison. The 198 scripted task 17 door recordings
were made from a frozen source export. For these the runner reads the commit
and source manifest digest from the episode's `fourfinger_verified.json`.
Of the 125 collector commits, 84 contain the general replay driver. The other
41 predate it. For those commits the bundle pairs a pinned later driver with
the recording's own scene, controller and assets. The runtime manifest identifies
the driver used for each commit.

For the 1,366 recordings that used ambientCG table materials, keep
`replay_assets/table_material/` with the episode. The runner uses the
recorded texture maps and the collector's original 48-entry catalog to preserve
the random draw at reset. Its report compares the selected material with the
archived color map.

The installer provides separate NumPy wheels for the recorded versions
(2.3.1, 2.5.3 and 2.5.4). An existing installation can
be selected with `--toolchain`, `--lab` and `--overlay`. The toolchain check
validates the packages, Lab commit and the recorded solver patch before replay.

For one public episode per task we verified the source selection, extracted the
original Zarr and checked the transition count and both the current and next
arrays for every field declared for physical replay. Five of these samples
store articulated object roots and joints. The other 45 store rigid object
states. These input checks are recorded separately from GPU replay results.
[50 episode input checks](newton-wuji2-physics-reports/episode-inputs.csv)

We separately tested one public episode per task/revision pair, 331 in all.
With each recording's NumPy version, the historical driver read its Zarr,
constructed its drive targets and reached the native environment factory with
the recorded settings. These checks stop before the GPU starts the scene.

The collector stored a shared B03 source fingerprint even for other tasks.
Recomputing it from the archived files matched 9,855 of 10,000 recordings.
The other 145 include 72 recorded from clean worktrees. All 9,156 file
references read by the fingerprint across the 125 source revisions matched
their original Git or Git LFS contents. Use the per-episode physics report to
check the actual reset, trajectory errors and task outcome.

### Physical replay across all 50 tasks

The [per-task GPU report](newton-wuji2-physics-reports/one-episode-per-task.json)
covers one public episode for each task on an RTX 4090 with driver 580.178.04.
All 50 ran to completion (12,218 transitions). 46 satisfied the recorded
trajectory tolerances, matched the first success step, and made zero state writes
during actions. The remaining samples were t02, t15, t21, t22. See the individual
rows for reset and trajectory errors, success timing, state writes and the
separate physics configuration comparison.

The initial selection included two episodes from modified collector worktrees
(t40 and t48). We chose a clean-source control for each before observing their
outcomes. The 50-task count uses the clean-source controls and retains the
original two runs as diagnostics. For a separate check of older collector
versions, six additional comparisons repeated the seed sequence used for prior
scene resets. All six still exceeded trajectory tolerances. These results apply
to the listed recordings and hardware.

#### Follow-up on the four failures

We repeated the four original episodes using the same acceptance criteria and runtime.
All 773 transitions executed. All four standard runs still failed strict verification.
The [follow-up results](newton-wuji2-physics-reports/four-task-follow-up.json)
include the recording and report hashes and identify which runs changed a diagnostic setting.

| Episode | What the follow-up established |
| --- | --- |
| t02, demo 3 | The recorded plug stays fixed relative to the power strip after seating. With native retention, the trajectory stays within tolerance, first success matches at step 438, and the collector writes the plug or cable state 1,088 times. With retention disabled, the first trajectory violation occurs at step 223. The episode finishes with zero writes and no success. |
| t15, demo 10 | One instrumented run passed all 101 steps, while a repeat failed. With identical candidate contact geometry at step 54, substep 0, two fresh runs each had 80 occupied contact groups and just two registered as active. The runs exported different contacts. Rebuilding the active index and fixing the export produced matching contact lists across all 404 substeps in two fresh runs. Both ran all 101 steps and first exceeded the original tolerance at step 48. |
| t21, demo 43 | The source session had 55 preceding attempts. The release contains 39 of them and the collection workstation retained 42. The other 13 were abandoned without preserving complete action trajectories. Replaying the immediately preceding operator actions restored first success at step 166. The hammer’s angular-velocity error reached 0.02509 rad/s at step 6, above the 0.005 rad/s limit. |
| t22, demo 16 | All 330 substeps matched the recorded hand commands, TCP commands, command flags and joint targets. One read-only run matched first success at step 65. Its trajectory had already exceeded tolerance at step 11. The recording reports that GPU determinism was not guaranteed. |

### Additional physical replay checks

We also ran the public release candidates on RTX 4090s and recorded both
passing and divergent trajectories. The JSON includes each episode ID, bundle
digest, driver version and first tolerance violations. Success steps start at
zero. [Sample results](newton-wuji2-physics-reports/additional-replays.json)

| Task and sample | Physical replay result |
| --- | --- |
| 02 two-stage charging, demo 3 | Replayed 439 steps. All recorded physics fields stayed within tolerance and first success matched at step 438. The strict check failed because the simulator counted 1,088 state writes after actions started. The native charging task uses direct object writes to hold seated plugs. The counter reports an aggregate for all writers. |
| 03 clear box lid, demo 13 | Replayed 296 steps and matched first success at 295. |
| 13 synchronized two-can loading, demo 2 | Replayed 176 steps and matched first success at 175. |
| 14 click mouse, demo 27 | Replayed 96 steps and matched first success at 95 while recording video. We decoded all 96 frames at 30 fps in each of the three views. |
| 15 synchronized drawers, demo 10 | On driver 580.196.07, rebuilding the scene replayed all 101 steps within tolerance and matched first success at 100. On a second RTX 4090 with driver 580.178.04 the same rebuilt-scene replay exceeded tolerance at step 73 and missed success. |
| 17 latched door, demo 1 | Replayed 180 steps with the frozen source and live cameras, and matched first success at 179. |
| 22 screwdriver handover, demo 16 | All 66 steps executed, with all recorded robot targets matched. Across two rebuilt-scene runs, the physical trace first exceeded tolerance at steps 11 and 28. Neither run reached the recorded handover success. |
| 23 two-handed photograph, demo 36 | Replayed all 271 steps and matched first success at 270. The selected table material and physics configuration matched. |
| 27 select the largest fitting ball, demo 12 | Replayed 128 steps and matched first success at 127. The selected Terrazzo013 material matched the recording. |
| 47 drill trigger, demo 30 | Replayed all 215 steps and matched first success at 214. The physics configuration matched. |

For the camera and drill samples, starting from the first reset of a freshly
constructed environment caused joint velocities to exceed tolerance at steps 85
and 25. Repeating each run on the same GPU with one seeded reset before the
episode reset matched every recorded field within tolerance, with maximum
joint velocity errors of zero. The reports include both runs of each sample. The screwdriver handover
recording declares GPU determinism as `not_guaranteed`. Both the target replay
and a diagnostic using the original operator actions applied the native
contact-dependent grasp force, and neither reproduced the recorded handover.

### Verified issue #18 examples

These three reports were produced with the initial issue #18 runtime in a separate process per episode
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
results cover the three named episodes.

### Original release inventory

At dataset revision `7e19e2675464ebff9742923b20267e5af5ad645e`, the 200 shards
contained 104,758 files across the 10,000 selected episodes. Each episode had
its raw Zarr archive, collection metadata, recording schema and replay manifest.
An audit of the published membership found no per-episode Newton physical replay
or cross-GPU acceptance reports. The original renderer export packaged the
preview source and V16 visual assets. It included a B03-specific runner and
omitted the general collector replay driver and revision-specific scene runtimes.
Comparing the 5,338 source files in that renderer snapshot with the collector
trees also identified the missing `newton_wuji2.py` environment, the Newton
wrist-flange collider builder and the B03 speculative contact implementation.
The snapshot did contain `abc_collection_env.py` and `newton_ground_truth.py`.
Neither copy matched the corresponding file in any of the 125 collector commits.
[Published dataset](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/7e19e2675464ebff9742923b20267e5af5ad645e/newton_wuji2) ·
[Original renderer exporter](https://github.com/TsinghuaC3I/HandsOn/blob/fee28452fa50d3ee906445f1717ce2449cc83798/scripts/newton_wuji2/export_runtime.py#L15-L32)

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

The preparation step uses Git to apply the per-camera wrist visibility fix to
the pinned runtime, relocates texture/MDL paths and records the patch and asset
hashes in `PORTABLE_RUNTIME.json`. It requires the exact validated
`OmniSurface.mdl` hash, changes no geometry or numeric material parameters,
and never edits the input episode. `HANDSON_OMNISURFACE_MDL` may point to the
installed Kit shader when its standard location cannot be discovered.

The renderer uses the acceptance sample's **V16 scene, 128 samples per pixel,
path tracing and OptiX denoising**. The head camera shows hardware on both
wrists. Each wrist camera hides its own near-field hardware and shows the
opposite wrist, including its link-7 shell, adapter and camera mount. The
published T03 reference videos used a shared wrist mask that also hid these
parts on the opposite arm. Use a new output directory when rerendering an
episode previously captured with that mask.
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
python3 scripts/newton_wuji2/index_physics_collection.py \
  --source ./newton-wuji2 --selection ./newton-wuji2/selection.jsonl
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
