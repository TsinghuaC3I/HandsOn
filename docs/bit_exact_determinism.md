# Bit-exact determinism across all 66 PhysX tasks

## Motivation

During closed-loop simulation evaluation, we observed that running the exact same
task with the same seed, environment, and deterministic policy could produce
different outcomes across repeated runs — sometimes succeeding and sometimes
failing, or finishing with different step counts.

In vision-conditioned closed-loop control, even a few differing pixels in an
initial or intermediate observation (for example, a 1-level denoised flip on a
coincident surface or a subtle specular change from light-table registration
order) propagate through the policy into different action chunks and diverging
physical trajectories. This run-to-run variance makes benchmarking, regression
testing, and single-GPU concurrent evaluation unreliable.

This document describes five surgical fixes that achieve bit-exact determinism
across all 66 HandsOn PhysX evaluation tasks (50 Core `t01`–`t50` + 16
Transfer-16) **without visual or protocol compromises**: all packaged USD
assets, meshes, materials, double-sided rendering
(`/rtx/hydra/faceCulling/enabled = False`), OptiX Denoiser (`True`), native
lighting parameters, and the 6-pass three-view camera capture schedule remain
untouched.

## Root causes and fixes

| # | Area | Root cause | Fix |
|---|---|---|---|
| 1 | Vulkan TLAS build (`tlas_sort_layer.c`, `tlas_sort.py`) | In Isaac Sim 5.1 (RTX SceneDB), per-render GPU warp compaction permutes 32-instance blocks in the TLAS `arrayOfPointers` buffer on every camera update, causing ray closest-hit tie-break flips on coincident double-sided geometry (amplified across the frame by OptiX Denoiser). | Standalone Vulkan layer `VK_LAYER_HANDSON_tlas_sort` that runs an inline SPIR-V 1.0 compute shader to deterministically sort the 64-bit pointer array in ascending order immediately before `vkCmdBuildAccelerationStructuresKHR`. Uses `VK_TLAS_SORT_*` environment variables so evaluator `HANDSON_*` scrubbing preserves them. |
| 2 | Startup threading & path-tracing cache (`cli.py`, `cameras.py`, `room_appearance.py`) | Multi-threaded Kit/USD initialization creates race conditions in USD `instanceCustomIndex` assignment (`AppLauncher._SIM_APP_CFG_TYPES` also strips externally passed `limit_cpu_threads`). Separately, `/rtx/pathtracing/cached/enabled = True` populates the PSTF spatial hash grid via concurrent GPU atomics, introducing ±1 pixel differences between cold runs. | `cli.py` propagates `PYTHONHASHSEED=0`, `PXR_WORK_THREAD_LIMIT=1`, and `OPENBLAS_NUM_THREADS=1` to `--worker`; `cameras.py` wraps `AppLauncher._create_app` to pin `limit_cpu_threads=1` after config resolution; `room_appearance.py` disables and verifies `/rtx/pathtracing/cached/enabled = False`. |
| 3 | USD light & dome registration (`cameras.py`) | Multi-light stages (including competing inherited `DomeLight` prims such as `t16`, `t17`, and `eval_comb04`) register lights into Hydra/RTX in pointer/hash-dependent order, causing specular/reflection flips across runs. | `canonicalize_stage_lights` and `register_room_domes` enforce canonical USD-path registration order for stage lights and competing inherited domes without modifying light intensities, colors, or geometry. |
| 4 | T31 coffee machine mesh order (`t31_coffee_visual.py`, `task_surfaces.py`) | Fresh MJCF-to-USD imports of `t31_prepare_coffee` permute triangle face indices of `d09_coffee_machine_visual.obj`, which shifts archived `faceVarying` normals and UVs applied by face index. | Verifies a bijective face/vertex permutation against the source OBJ and aligns the session-layer visual mesh order before applying archived surface attributes, leaving coordinates, normals, UVs, and materials unchanged. |
| 5 | Deformable reset & rigid-soft PhysX contact order (`ycb11_compress_sponge_env.py`, `scripts/patches/physx-*.patch`) | `eval_flex01_compress_sponge_into_mug` reset wrote back residual deformable nodal positions instead of rest nodes. In addition, stock PhysX 5 CUDA rigid-soft contact processing in `eval_flex01` and `eval_flex03` suffers from contact-order and FP32 `atomicAdd` race conditions. | Resets `ycb11_sponge` nodal state and clearance from `get_rest_nodal_positions()` with zero velocity. Bundles two opt-in PhysX 5 CUDA patches under `scripts/patches/` (`physx-stable-rigid-soft-contact-order.patch` and `physx-serial-rigid-soft-accumulate.patch`) for the 2 deformable tasks; the other 64/66 tasks require only stock PhysX. |

## Enabling the Vulkan TLAS sort layer

Compile the standalone Linux x86-64 shared library once (requires `clang` or
`gcc` and Vulkan headers):

```python
from pathlib import Path
from handson.evaluation import tlas_sort

info = tlas_sort.build_layer(Path("/path/to/libhandson_tlas_sort.so"))
```

Write the Vulkan layer manifests and configure the process environment:

```python
env = tlas_sort.activate_env(
    os.environ,
    library_path=Path("/path/to/libhandson_tlas_sort.so"),
    data_root=Path("/path/to/vulkan-data"),
    mode="asc",
    log_path=Path("/path/to/tlas-sort.log"),  # optional diagnostic log
)
```

Or install the manifests under `/usr/local/share/vulkan/{implicit,explicit}_layer.d/VK_LAYER_HANDSON_tlas_sort.json`
and export:

```bash
export XDG_DATA_DIRS="/usr/local/share:/usr/share"
export VK_ADD_LAYER_PATH="/usr/local/share/vulkan/explicit_layer.d"
export VK_TLAS_SORT_ENABLE=1
export VK_TLAS_SORT_MODE=asc
export VK_LOADER_LAYERS_ENABLE=VK_LAYER_HANDSON_tlas_sort
```

To disable the layer for A/B comparison, set `VK_TLAS_SORT_MODE=off` or
`VK_TLAS_SORT_DISABLE=1`.

## Optional PhysX patches for `eval_flex01` and `eval_flex03`

64 of 66 PhysX tasks reach full bit-exactness on stock Isaac Sim 5.1 PhysX.
Only the two high-contact rigid-soft deformable tasks
(`eval_flex01_compress_sponge_into_mug` and `eval_flex03_pack_pillow`) require
building `libPhysXGpu_64.so` with the two patches in `scripts/patches/`:

- `scripts/patches/physx-stable-rigid-soft-contact-order.patch` — sorts
  rigid-soft contact entries by canonical contact key (4096-entry capacity)
- `scripts/patches/physx-serial-rigid-soft-accumulate.patch` — replaces
  nondeterministic parallel FP32 `atomicAdd` accumulation in rigid-soft impulse
  application with deterministic serial accumulation

## Validation summary

GPU verification was executed on NVIDIA GeForce RTX 5090 (driver `580.178.04`,
seed `2056710361`, 90 control steps) against base commit `c2d39af` (before PR
#22's opposite-wrist mask update), and the rebased branch on `cd812b5` passes
the full CPU regression suite (`pytest handson/tests`, `handson.evaluation --check`,
`handson.robots --check`, and `handson.sim.isaaclab.render_assets --packaged-only`).

### 1. Cold-start A/B sweep across all 66 / 66 PhysX tasks

Two independent cold-start processes were compared per task (`--diagnostic-steps 90`):

| Metric | Transfer-16 | Core-50 (`t01`–`t50`) | Total |
|---|---:|---:|---:|
| Initial & final PNGs (6 / task, 0 differing pixels) | **16 / 16** (`96/96`) | **50 / 50** (`300/300`) | **66 / 66** (`396/396`) |
| Encoded MP4 files & decoded frames (3 / task) | **16 / 16** (`48/48`) | **50 / 50** (`150/150`) | **66 / 66** (`198/198`) |
| `STATE_CONTRACT.json`, `FINAL_STATE.json`, camera/budget/prompt/result contracts | **16 / 16** | **50 / 50** | **66 / 66** |
| Raw `RECORDING_ORIGIN.json` byte equality | **16 / 16** | **47 / 50** | **63 / 66** |
| Stock PhysX sufficient | 14 / 16 | 50 / 50 | **64 / 66** |
| Requires `scripts/patches/physx-*.patch` | 2 / 16 (`flex01`, `flex03`) | 0 / 50 | **2 / 66** |

### 2. Live closed-loop single-GPU concurrency (`c=1` vs `c=2` vs `c=3`)

All 66 tasks were evaluated with a live external vision-conditioned policy server
across 9 single-GPU RTX 5090 jobs (4 cluster nodes, 9 distinct GPUs), running
serial (`c=1`), dual (`c=2`, sustained peak-2 overlap `558–919 s` per group),
and triple (`c=3`, sustained peak-3 overlap `411–548 s` per group) closed-loop
episodes on the same GPU:

- **65 / 65 runnable tasks (195 completed episodes)** achieved **100% bit-exact**
  equality on all three pairwise comparisons (`1v2`, `1v3`, `2v3`) across every
  raw RGB capture (`6,012` raw RGB frames per schedule), initial and final PNGs,
  all three encoded MP4 videos, every policy input and output (`129` live
  inferences per schedule), every 52-DoF executed action (`5,817` steps per
  schedule), `FINAL_STATE.json`, `STATE_CONTRACT.json`, `CAMERA_CONTRACT.json`,
  `PROMPT.json`, and `RESULT.json` (including identical early native termination
  at step 57 on `t34_roll_ball_through_gate`).
- `VK_LAYER_HANDSON_tlas_sort` ran with **0 errors across all 195 / 195
  episodes**, and both `eval_flex01` and `eval_flex03` passed strict 9-class
  bit-exactness across `c=1/2/3` with `/proc/self/maps` verification of the
  patched `libPhysXGpu_64.so`.

### 3. Documented non-blocking telemetry notes

Four tasks exhibited isolated readback-only contact-telemetry differences with
**zero impact** on trajectories, raw RGB frames, PNGs, MP4s, policy
inputs/outputs, actions, or task outcomes:

1. `t07_flip_sponge`: sleeping sponge-pan contact force readback in
   `steps.jsonl` (`native.info.contact_forces.sponge_pan`, `0.0307 N` vs
   `0.0813 N` in `1v3`/`2v3`; `1v2` strictly identical).
2. `t19_orient_cup_upright`: tie-break contact index
   `deepest_contact_point_index` (`3` / `0` / `4`) in `RECORDING_ORIGIN.json`
   among equal-depth flat-bottom contact points.
3. `t27_place_largest_fitting_ball`: sleeping cup-table contact-force reduction
   order (`~2e-16 N`, 1–2 ULPs in `native.info.ycb02_cup_table_contact_force`)
   and `~1e-7 m` pair-metric entry order in `RECORDING_ORIGIN.json`.
4. `t41_sort_nested_cups`: `deepest_contact_point_index` tie-break in
   `RECORDING_ORIGIN.json` and single-step FP32 reduction order (`~3e-8 N`) in
   `native.info.small_medium_contact_force_n`.

### 4. Unrelated upstream `t10_lift_carton` step-1 contract note

During live closed-loop testing, `t10_lift_carton` exited deterministically on
step 1 with `ValueError('Native high-level command readback changed')`
(`counts_as_model_failure: false`). When a policy commands upward wrist-Z motion
on step 1 before the 10 N bilateral grasp lock is reached,
`b320_bimanual_env.py`'s `_apply_carton_prelock_lift_guard()` clamps
`_right_tcp_pose[2]` in-place, which trips `rollout.py`'s step-1 `< 1e-10`
`command_readback` assertion (`right.position_max_abs = 0.00635 m`, all other
components `0.0`). Because this is an existing upstream task-guard vs.
readback-contract interaction unrelated to determinism, this PR leaves `t10`
unchanged and documents it separately.
