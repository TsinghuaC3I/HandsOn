# Policy integration

Run every task with `python -m handson.evaluation --task TASK`. The evaluator
uses the paper's measured-state codec, synchronous native rollout, split camera
capture, approved task settings and evaluation budgets. Each invocation starts
one fresh Isaac Sim worker. Use a new output directory for every episode.

## Packaged paper models

For the paper checkpoints, use the native adapters and launch commands in
[paper model evaluation](paper-models.md). Pass `--model` to the evaluator so
execution horizons and HY history are selected and checked automatically.
The generic protocol below remains available for custom policies.

The packaged model server also requires the public `task` identifier as a
scalar string in the NPZ request. The evaluator supplies it automatically;
it binds task language and preserves the original task-specific noise stream.

## Observation and action contract

State is a finite float32 vector of length 52, ordered **right, then left**.
Each 26-value block contains world palm position (xyz, metres), world palm
rotation vector (xyz, radians), and 20 measured Wuji finger joint positions
(radians, finger-major order). State comes from the actual articulation.

Actions have shape `(action_horizon, 52)` with the same order and units.
They are absolute world commands. The evaluator converts rotation vectors
to wxyz quaternions and passes named right/left commands to the native
controller, preserving its limits and contact guards. There is no additional
delta conversion, single-hand mask or action rescaling.

| Camera | Websocket key | HTTP key | RGB uint8 shape |
| --- | --- | --- | --- |
| Main | `base` | `front` | `(480, 854, 3)` |
| Left wrist | `wrist_left` | `wrist_left` | `(480, 848, 3)` |
| Right wrist | `wrist_right` | `wrist_right` | `(480, 848, 3)` |

Both transports also receive `state` and `prompt`. Model-side resizing,
normalization and checkpoint-specific transforms belong to the policy server.
The server returns physical EEF52 commands in `actions`.

### Camera-frame policies

For a fixed main-camera reference frame, use `cameras.main.nominal_world_pose_opengl`
from the [public calibration](../handson/handson/evaluation/camera_contract.json).
This matrix maps OpenGL camera coordinates to world coordinates. For an
optical frame with x right, y down and z forward, convert the axes once.
The example reads the static calibration from the repository root.
`T_A_B` maps coordinates from B to A. Each palm pose is a 4×4 homogeneous
transform.

```python
import json
from pathlib import Path

import numpy as np

path = Path("handson/handson/evaluation/camera_contract.json")
main = json.loads(path.read_text())["cameras"]["main"]
T_world_gl = np.asarray(main["nominal_world_pose_opengl"])
T_world_optical = T_world_gl @ np.diag([1, -1, -1, 1])
T_optical_world = np.linalg.inv(T_world_optical)

def encode_palm(T_world_palm):
    return T_optical_world @ T_world_palm

def decode_target(T_optical_target):
    return T_world_optical @ T_optical_target
```

Apply the transform to each palm, leaving finger joint angles unchanged.
If the model predicts deltas, compose them into absolute optical-frame
targets before calling `decode_target`.
Return absolute world positions and rotation vectors in right-first EEF52
order. The evaluator samples a [mount perturbation](../handson/handson/evaluation/camera_randomization.py)
once per episode, up to ±2 mm and ±0.3° per axis. The nominal transform stays
fixed. If you estimate a correction, use only the current episode's permitted
observations. The [leaderboard rules](../leaderboard/README.md#camera-calibration)
also apply to preprocessing and action decoding.

## Python environment interface

All 66 task configs inherit the same public factory. Policy mode accepts one
52-value physical action per step and returns measured `state` plus `front`,
`wrist_left` and `wrist_right` when images are enabled:

```python
from handson.tasks import CONFIG_MAPPING

with CONFIG_MAPPING["t12_load_and_start_microwave"]().get_environment(
    policy_mode=True, image_obs=True, headless=True,
) as env:
    observation, info = env.reset(seed=1)
    action = observation["state"].copy()  # diagnostic measured-pose hold
    observation, reward, terminated, truncated, info = env.step(action)
```

The wrapper and formal rollout share `handson.eef52.EEF52Control`. Neither
uses privileged task features or the last command as measured policy state.
This factory retains the native task lifecycle; run `handson.evaluation` for
paper stable-origin initialization, calibrated split-view capture, task budgets
and formal result receipts. `image_obs=False` exposes measured state only.

Collection and trajectory replay use the explicitly named
`get_native_environment(...)` factory with their original recorded action and
observation layouts. `get_environment(policy_mode=False)` retains collection
behavior. Code that previously supplied 54/46-value actions in policy mode must
use the native factory or convert its actions to EEF52.

## Module boundaries and extension points

- `handson.interfaces`: lightweight policy protocol, dimensions, view names
  and input/output validation; no simulator or model framework imports.
- `handson.tasks.registry.TASKS`: all task identifiers, splits, checkpoint
  names, goal readers and native evaluation hooks. Language/goal assets live
  under `handson/tasks/assets` and are shared with model servers.
- `handson.evaluation`: episode lifecycle, rendering, transport, recording
  and result handling. Each rollout owns its `ImageHistory` and `StateHistory`.
  HTTP, websocket and held-action clients own their transports without changing
  global methods or the global HTTP opener. Task-specific hooks live in `task_adapters`.
- `handson.policies.profiles.PROFILES`: model loader, accepted asset options,
  task splits, history/horizons and original noise-stream settings. Add a model
  here and implement `Policy.predict(state, images, prompt, seed)` in an adapter;
  return the full native horizon. The server selects the executed prefix.
- `handson.policies.native` and `vendor`: original model implementation and
  preprocessing. Run one model per process to isolate upstream import names.

Isaac Sim still runs one episode per worker process: native scene initialization
has process-wide Kit state and camera/trace installation. Instance-owned policy
clients do not imply that multiple Isaac simulations can share a process.

## Transports

For an OpenPI websocket server:

```bash
pip install -e ./openpi/packages/openpi-client
python -m handson.evaluation --task t12_load_and_start_microwave \
  --host 127.0.0.1 --port 8000 --output outputs/policy-microwave
```

`--policy-metadata expected.json` verifies exact keys in the websocket
handshake. Include the checkpoint identity in server metadata.

The paper HTTP transport uses GET for model metadata and POST for a NumPy NPZ
packet with `Content-Type: application/octet-stream`. POST also includes scalar
`seed` and `request`; the response is JSON containing `actions`. Expected
metadata with a checkpoint identity is required:

```bash
python -m handson.evaluation --task t12_load_and_start_microwave \
  --policy-url http://127.0.0.1:8000/tasks/t12_load_and_start_microwave \
  --policy-metadata expected.json --output outputs/http-microwave
```

The default action horizon is 30. A checkpoint that executes 16 actions per
request uses `--action-horizon 16 --render-stride 16`. For HTTP image history,
set the checkpoint's `--history-frames` and `--history-stride`; render stride
must equal history stride and divide the horizon. Images then have a leading
history dimension, oldest first. The initial image fills missing past frames.
No future state or demonstration action is supplied.

### Measured state history

Both OpenPI websocket and HTTP NPZ requests always include the current
`state` with shape `(52,)`. Set `--state-history-frames N` above 1 to also
receive `state_history`, a float32 array of shape `(N, 52)` ordered from oldest
to newest. Its last row equals `state`. Both state history flags take positive
integers and default to 1, so the default request has no `state_history` key.

In this example the evaluator requests actions and captures images every 20
control steps. Each request includes the latest 31 measurements at 30 Hz.

```bash
python -m handson.evaluation --task t12_load_and_start_microwave \
  --host 127.0.0.1 --port 8000 --action-horizon 20 --render-stride 20 \
  --state-history-frames 31 --state-history-stride 1 --output outputs/state-history
```

Custom servers can read `request["state_history"]` from the websocket
observation or the loaded NPZ packet. The packaged paper adapters continue
to use only the current `state` for proprioception.

The evaluator records measured EEF52 states across action chunks. It starts
each episode with the initial measurement and repeats it for missing history.
`--state-history-stride` counts control steps back from the current request,
independently of image history and rendering. With five frames and stride 7,
the request at step 20 contains steps `[0, 0, 6, 13, 20]`, and the request at
step 40 contains `[12, 19, 26, 33, 40]`. No extra renders or requests are needed.

State history requires a policy connection. Use `--max-policy-steps` for a
bounded run with a server. The `--diagnostic-steps` hold mode has no server.

The CLI records `state_history_frames` and `state_history_stride` together in
`JOB.json` under `policy_probe`. If you call `run_episode` directly, put both
keys in `policy` when enabled and omit both when disabled. Older receipts
remain valid. See the [submission guide](../leaderboard/README.md) for
recording these settings in leaderboard metadata.

## Rendering and timing

All cameras use the packaged detailed appearance and original calibration.
Capture performs six render passes per view with the original exposure and
obstruction visibility. It cannot advance physics or change measured robot
state. Seeded mount jitter stays fixed within the episode. Videos sample live
frames at `30 / render_stride` fps; this is playback cadence, not real-time
performance. The default stride is 30.

Actual action time is checked as `physics_dt * n_substeps = 1/30`. Budgets live
in `handson/evaluation/budgets.json`. Core tasks retain their frozen native
control and initialization parameters, including the approved task-specific
boundaries. Transfer tasks use the original native recording-origin lifecycle.

Instructions bind to the native seeded goal. The original language sampler
chooses canonical text with probability 0.2 and otherwise one of 32 training
paraphrases, independently of environment randomness. It samples once per
episode and never uses the eight held-out paraphrases. Public task identifiers
give these draws a new identity. Historical per-model frozen goal distributions
and exact trial draws are not recreated; compare scores only under matching
seed, goal, language, checkpoint and runtime protocols.

## Results and diagnostics

`RESULT.json` records completion, native success, action count, timing and video
paths. `PROMPT.json`, `SETTING_SELECTION.json` (where applicable), `BUDGET.json`,
`JOB.json`, `STATE_CONTRACT.json` and `RENDERING.json` record the effective
protocol. Infrastructure errors produce `ERROR.json` and a nonzero CLI exit.
A completed result is required even if Kit exits with code zero.

```bash
python -m handson.evaluation --task t12_load_and_start_microwave \
  --diagnostic-steps 90 --output outputs/diagnostic
```

Diagnostics hold measured poses and return `success: null` and
`counts_as_formal_trial: false`. They exercise reset, state/action encoding,
native stepping and camera recording, without measuring policy performance.
`--check` constructs all 66 factories without Isaac Sim; it does not certify
reset, rendering or task completion.

The paper's carton protocol records raw force without failing or terminating
on force magnitude; bilateral support, lift, three-second hold and drop checks
remain active. The instruction's 12 N clause is waived for scoring.
In [v1.2](releases/v1.2.md), the latched-door instruction follows the checker.
Press the near lever with the right hand to at least 25° for five consecutive
control steps. After unlocking, push with the left hand until the door reaches
at least 45°. Archived paper trials keep their original sentences. The bundled
HTTP client and server use the trial index to verify historical T17 inputs.
For public trials, pass the packaged instruction unchanged.
