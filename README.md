<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pics/naturewill-logotype-dark.svg">
    <img src="docs/pics/naturewill-logotype.svg" alt="NatureWill" width="120">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="docs/pics/handson-lockup-dark.png 1x, docs/pics/handson-lockup-dark@2x.png 2x">
    <img src="docs/pics/handson-lockup.png"
         srcset="docs/pics/handson-lockup.png 1x, docs/pics/handson-lockup@2x.png 2x"
         alt="HandsOn" width="520" align="bottom">
  </picture><br>
  <strong>A Large-Scale Simulation Benchmark for Generalizable Dexterous Manipulation</strong><br>
  <strong><a href="https://iclr.cc/Conferences/2027">ICLR 2027</a></strong>
</p>

<p align="center">
  <a href="https://llltttwww.github.io/HandsOn-website/"><img src="docs/pics/badges/project-page.svg" alt="Project Page" height="28"></a>&ensp;
  <a href="https://arxiv.org/abs/2610.26765"><img src="docs/pics/badges/paper.svg" alt="Paper (arXiv)" height="28"></a>&ensp;
  <a href="https://huggingface.co/datasets/Cyan666/HandsOn-Datasets"><img src="docs/pics/badges/hugging-face.svg" alt="Hugging Face Dataset" height="28"></a>&ensp;
  <a href="https://llltttwww.github.io/HandsOn-website/leaderboard.html"><img src="docs/pics/badges/leaderboard.svg" alt="Leaderboard" height="28"></a>
</p>

HandsOn is a simulation data platform and benchmark for dexterous manipulation,
built on NVIDIA Isaac Sim 5.1 with a ROKAE–Wuji bimanual platform.  It provides
**66 tasks** verified through human demonstrations, **18,000 curated
demonstrations** (6,053,555 timesteps at 30 Hz), high-fidelity re-rendering, and
visual and goal-preserving prompt randomization.

<p align="center">
  <img src="docs/pics/handson-overview.png" alt="HandsOn paper overview: robot platform, representative tasks, dataset statistics, and Core-50 evaluation results" width="1000">
</p>

> 📦 **Dataset releases:** The paper corpus contains **18,000 PhysX/Wuji1 demonstrations**.
> [Per-frame object and robot states](scripts/physx_wuji1/README.md) are available for every paper episode.
> Two Newton releases add **10,000 raw trajectories each** for
> [Wuji Hand 2](docs/newton-wuji2-dataset.md) and
> [Sharpa Wave W02](scripts/newton_sharpa_w02/README.md).
> Each release contains 200 trajectories per Core task.

- 🎯 **Core-50** — 50 tasks with demonstrations and execution tests, spanning
  functional tool use, numerical and spatial grounding, articulation,
  pick-and-place, and bimanual coordination.
- 🧭 **Transfer-16** — 16 evaluation-only tasks, with no target-task
  demonstrations, covering asset and relation transfer, skill composition
  (6 compositional tasks), and deformable manipulation (3 tasks).

## 📰 News

- **2026-12-31 — [HandsOn v1.2](docs/releases/v1.2.md).** T17 now asks the right hand to press the lever and the left hand to open the door. Comb03 now records lid contacts for both hands. The new `handson-eval-v1.2` protocol keeps the public seeds and trial budgets. Historical scores and ranks are unchanged.

- **2026-12-21 — [HandsOn v1.1](docs/releases/v1.1.md).** Seven tasks now use revised interaction or scoring rules. The laptop hinge is passive, and T22 uses the screwdriver's collision geometry for scoring. Existing leaderboard scores and ranks are unchanged. See the [release notes](docs/releases/v1.1.md) for comparisons and reproduction instructions.
- **2026-12-16 — 🎉 [HandsOn](https://arxiv.org/abs/2610.26765) has been accepted at [ICLR 2027](https://iclr.cc/Conferences/2027)!**
- **2026-12-12 — PhysX/Wuji1 privileged states.** [Download recorded poses, velocities and joint states](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/physx_wuji1_states) for 6,053,555 frames. The [three-view RGB-D tool](scripts/physx_wuji1/README.md) reconstructs selected frames from measured states and checks them against the original videos.
- **2026-12-12 — GPT-6.3 Astra results.** The zero-shot `move_eef` controller succeeded on 110 of 660 trials (16.7%) with a 100-call budget per trial. See the [results and protocol](docs/gpt63-astra-results.md).
- **2026-12-12 — Newton visual replay for all 50 Core tasks.** [Wuji Hand 2](docs/newton-wuji2-dataset.md#render-the-three-camera-videos) and [Sharpa Wave W02](scripts/newton_sharpa_w02/README.md#render) now use the same HandsOn task scenes and calibrated cameras. Each wrist camera keeps the opposite wrist visible. See the [per-task checks and occlusion notes](scripts/newton_render/README.md).
- **2026-12-12 — ROKAE AR5 + Sharpa Wave W02.** Released [10,000 raw Newton trajectories](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_sharpa_w02) recorded with SolverSteel at 30 Hz. See the [three-view renderer](scripts/newton_sharpa_w02/README.md) and [folding fan example](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_sharpa_w02/examples/task48).
- **2026-12-06 — First community leaderboard entry.** [GigaWorld-Policy-0.6](leaderboard/submissions/20261204_gigaai_gigaworld-policy-0.6) from GigaAI Team joins the [leaderboard](https://llltttwww.github.io/HandsOn-website/leaderboard.html) with 23.4% overall success.
- **2026-11-28 — GPT-6.2 Astra results.** Zero-shot with `move_eef` and a 100-call budget: 51/660 (7.7%) overall; [results and protocol](docs/gpt62-astra-results.md).
- **2026-11-17 — Open leaderboard submissions.** Other teams can submit results under the frozen `handson-eval-v1` protocol; see the [submission guide](leaderboard/README.md).
- **2026-11-12 — Unified leaderboard.** Core-50, Transfer-16 and 66-task overall success for the paper models and prompted controllers in [one table](docs/leaderboard.md).
- **2026-11-08 — Newton + Wuji Hand 2 data.** Released [10,000 raw trajectories](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_wuji2), 200 per Core task selected by shortest duration, and the [V16/Wuji2 rendering code and method](docs/newton-wuji2-dataset.md).
- **2026-11-03 — Upload weights.** Released the eight paper multi-task [checkpoints on Hugging Face](https://huggingface.co/Cyan666/HandsOn-Checkpoints).
- **2026-11-02 — Fix reset bugs.** Fixed task reset bugs and restored the paper evaluation workflow ([#7](https://github.com/TsinghuaC3I/HandsOn/pull/7)).
- **2026-10-20 — Initial commit.** Released the HandsOn code and task suite ([commit](https://github.com/TsinghuaC3I/HandsOn/commit/be2b59aad016869e8cede1f485d64e3c2d191685)).

## 📚 Documentation

| Guide | What it covers |
| :-- | :-- |
| [Task reference](docs/tasks.md) | A one-line description of every one of the 66 tasks |
| [Installation and testing](docs/installation.md) | Simulator environment, CPU test lock and validation limits |
| [Paper model evaluation](docs/paper-models.md) | Inference environments for the eight multi-task models and single-task DP |
| [Policy integration](docs/custom_policy_integration.md) | Policy contract, transports, history inputs and scoring exceptions |
| [Default rendering](docs/rendering.md) | Asset and capture contracts of the default appearance |
| [Newton evaluation](docs/newton-evaluation.md) | Optional Newton backend for insert-peg and place-fruit-in-bucket |
| [Newton + Wuji2 trajectories](docs/newton-wuji2-dataset.md) | 10,000 raw trajectories from 50 tasks, three-view rendering, and [recording-era Newton physical replay](docs/newton-wuji2-dataset.md#physical-replay) |
| [Newton + Sharpa Wave W02 trajectories](scripts/newton_sharpa_w02/README.md) | Download one shard, prepare W02 visuals and render recorded poses in the HandsOn scene. See [task coverage](scripts/newton_sharpa_w02/README.md#coverage). |
| [Expert replay](docs/expert-replay.md) | Replaying released expert episodes, with tested scope and limits |
| [PhysX/Wuji1 states and RGB-D](scripts/physx_wuji1/README.md) | Read a pose by public episode and frame, reconstruct three views, and compare with the original videos |
| [Leaderboard](docs/leaderboard.md) · [submission guide](leaderboard/README.md) | The unified table, its protocol and how to submit |

## 🗂️ Repository layout

```text
handson/                    Python package
  handson/interfaces.py     shared policy protocol and validation
  handson/eef52.py          measured state and physical action adapter
  handson/tasks/            unified registry, native factories and language assets
  handson/sim/isaaclab/     Isaac Lab environment implementations
  handson/sim/isaacsim/     Isaac Sim runtime helpers
  handson/sim/envs/         shared env utilities and task assets
  handson/robots/           portable robot descriptions and source catalog
  handson/runtime/          task registry and runtime support
  handson/evaluation/       shared rollout, transports and paper protocol data
  handson/policies/         paper model registry, adapters and native sources
  handson_openpi_client/    compatibility alias for the evaluation entry
configs/                    per-task evaluation configs
  multi_task/               one YAML per released task (66)
  rand_obj/                 legacy object-randomization configs (8 tasks)
  rand_full/                legacy full-randomization configs (8 tasks)
taskdev/                    task-development contract and acceptance gate
scripts/                    collection, playback and validation utilities
openpi/                     adapted OpenPI π0.5 training/serving stack
```

## 🏷️ Task naming

Every task is named `<paper-id>_<paper-name-slug>`:

| Range | Meaning |
|---|---|
| `t01_…` – `t50_…` | Core-50, numbered as in the manuscript |
| `eval_comb01_…` – `eval_comb06_…` | Transfer-16 compositional tasks |
| `eval_gen01_…` – `eval_gen07_…` | Transfer-16 generalization tasks |
| `eval_flex01_…` – `eval_flex03_…` | Transfer-16 deformable tasks |

The `t` prefix keeps each directory importable as a Python module.  The number
is the task id used in the manuscript.

Examples: `t12_load_and_start_microwave`, `t37_scrub_bottle`,
`eval_comb02_open_laptop_and_click_mouse`, `eval_flex02_fold_towel_twice`.

A one-line description of every task is in **[docs/tasks.md](docs/tasks.md)**.

## 🛠️ Installation

The default PhysX environment requires **Python 3.11**, NVIDIA Isaac Sim **5.1.0.0**,
Isaac Lab **v2.3.2** (Python package version 0.54.2), and an NVIDIA GPU.
Use the NVIDIA installation instructions for the simulator and Lab. In that
environment, install HandsOn from the repository root:

```bash
python -m pip install -c requirements/simulator-constraints.txt -e ./handson
python -m pip check
```

The package uses `numpy==1.26.0` and `typing-extensions==4.12.2` as required by
Isaac Sim 5.1, and `gymnasium==1.2.1` as required by Isaac Lab v2.3.2.
Model servers have separate environments; see [paper models](docs/paper-models.md).
See [installation and testing](docs/installation.md) for the CPU test lock,
upstream NVIDIA dependency conflicts, and validation limits.

The optional [Newton evaluator](docs/newton-evaluation.md) uses a separate
Python 3.12 / Isaac Sim 6 environment. Its current task scope is insert-peg and
place-fruit-in-bucket, with the same default appearance and policy interface.

## 🚀 Quick start

The demonstration dataset is optional. The paper ROKAE/Wuji robot and prepared
rendering assets are bundled, with [source and license records](docs/robot-assets.md).
Install `ffmpeg` on `PATH` and run the evaluation entry with held measured commands:

```bash
python -m handson.evaluation --list
python -m handson.evaluation --task t12_load_and_start_microwave \
    --diagnostic-steps 90 --seed 0 --output outputs/microwave
```

This writes three camera videos, initial/final PNGs and runtime receipts.
It is a diagnostic and does not produce a policy score.

## 🧪 Evaluation

The release includes adapters for π0.5, DM0.5, HY-Embodied-0.5-VLA,
LingBot-VLA, OpenWAM, FastWAM, Motus, Spatial Forcing and single-task DP.
Follow [paper model evaluation](docs/paper-models.md) to install the separate
inference environment and launch the selected checkpoint. Then, in the
simulator environment:

```bash
python -m handson.evaluation --model openwam --task t12_load_and_start_microwave \
    --policy-url http://127.0.0.1:8000 --policy-metadata policy-metadata.json \
    --seed 0 --output outputs/openwam-microwave
```

The model profile selects the correct execution length and history settings.
For the archived inputs of a Core-50 paper trial, replace `--seed 0` with
`--paper-trial 0` (indices 0–99). This selects the recorded accepted reset
candidate, goal, instruction and task setting for that model. The same inputs
can be inspected without starting the simulator:

```bash
python -m handson.evaluation --model openwam --task t24_place_ball_in_bowl \
    --paper-trial 0 --inspect-paper-trial
```

This restores inputs, not a historical simulator snapshot or the campaign's
retry scheduler. See [the alignment audit](docs/trajectory-alignment.md#archived-core-trial-inputs)
for validation coverage and remaining gaps.

The default evaluator uses the paper's native EEF52 execution and three-view
capture code. A custom OpenPI websocket policy can also use the transport entry:

```bash
pip install -e ./openpi/packages/openpi-client
python -m handson.evaluation --task t12_load_and_start_microwave \
    --host 127.0.0.1 --port 8000 --seed 0 --output outputs/policy-microwave
```

All 66 PhysX tasks use this entry. Actions execute at 30 Hz under the published
3×P75 budgets (with three deformable-task native-duration exceptions).
Task settings are selected before construction. In seed-only mode, one
instruction is sampled from the paper language bank for the actual reset goal;
`--paper-trial` uses the archived goal and instruction instead. See [the policy contract](docs/custom_policy_integration.md)
for transports, checkpoint identity, history inputs and scoring exceptions.

The previous `handson_openpi_client.cli.evaluate --config ...` command is an
alias to this evaluator. It reads only `env_name` from the YAML; old camera,
hand, prompt and timeout fields do not override the packaged protocol.

## 🎨 Default rendering

The release includes ROKAE arm and Wuji hand meshes, converted visual layers,
routed wrist cables, station CAD and PBR room materials. Core evaluation also
loads the recorded task-object surface layers; Transfer retains its native
task-object appearance. These resources are installed before physics
initialization, preserving collision geometry, controllers and native success
conditions. See [the restoration audit](docs/trajectory-alignment.md) for scope.
The renderer uses path tracing with 32 samples per pixel. No appearance switch
is required. Missing or altered assets produce an integrity error.

![HandsOn EVAL-Flex02: Fold Towel Twice](docs/pics/fold-towel.png)

**EVAL-Flex02 — Fold Towel Twice.** Two hands grasp and fold a deformable towel,
creating folds and wrinkles through contact-rich cloth manipulation.

Verify the installed asset bundle without starting the simulator:

```bash
python -m handson.sim.isaaclab.render_assets
```

The preview writes the image and a `.render.json` receipt identifying the
loaded assets and physical-scene invariance checks. Its operator camera is
separate from the environment's policy observation cameras. See
[rendering](docs/rendering.md) for the asset and capture contracts.

The installed-package validation results, task matrix and three-view samples are in [release validation](docs/release-validation.md).

## 💾 Dataset

The Hugging Face repository hosts the paper corpus and two raw Newton releases.
Each Newton release has its own selection manifest and rendering instructions.

| Backend | Release status | Contents |
|---|---|---|
| **PhysX** | Released: [`HandsOn-Datasets`](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets) | 18,000 curated trajectories (15,178 train / 2,822 validation), in LeRobot v2.1 format |
| **PhysX/Wuji1 supplement** | [Privileged states](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/physx_wuji1_states) | The same 18,000 episodes with per-frame object and robot states, [RGB-D samples and rendering instructions](scripts/physx_wuji1/README.md) |
| **Newton + Wuji2** | Released: [`newton_wuji2/`](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_wuji2) | 10,000 raw trajectories, shortest 200 per Core task; [three-view rendering](docs/newton-wuji2-dataset.md) |
| **Newton + Sharpa Wave W02** | Released: [`newton_sharpa_w02/`](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_sharpa_w02) | 10,000 raw SolverSteel trajectories, 5,439,036 steps at 30 Hz. [Download and visual replay](scripts/newton_sharpa_w02/README.md) |

The PhysX paper corpus contains 18,000 trajectories / 6,053,555 timesteps at 30 Hz, with three synchronized
RGB streams per episode (front 854×480, two wrist views at 848×480).  The
package also carries `norm_stats.json`, the split definition, and the
provenance manifests used for the manuscript's checksums.

```bash
pip install "huggingface_hub[cli]"
hf download Cyan666/HandsOn-Datasets --repo-type=dataset --local-dir ./handson-data \
  --exclude "newton_wuji2/*" "newton_sharpa_w02/*" "physx_wuji1_states/*"
```

`meta/info.json` describes the feature schema; `code/training_reader.py`
inside the package reads the split directly:

```bash
python -m pip install numpy pyarrow av Pillow
```

```python
from pathlib import Path
import sys

root = Path("handson-data").resolve()
sys.path.insert(0, str(root / "code"))
from training_reader import HandsOnDataset

dataset = HandsOnDataset(root, horizon=16, split="train")
dataset.set_epoch(0)
sample = dataset[0]
print(sample["observation.state"].shape)  # (52,)
print(sample["action"].shape)             # (16, 52)
print(sample["action_valid_mask"].shape)  # (16, 52)
```

Use `action_valid_mask` to select valid targets before averaging the action
loss. In some recordings finger commands begin before the wrist pose controller
activates. The mask keeps those finger commands and excludes inactive wrist
targets, padding and unused arms. If you already have the data, update only
[`code/training_reader.py`](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/blob/main/code/training_reader.py).
See the [dataset card](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets#features-and-action-convention)
for the mask convention and an example.

## 🔁 Expert action replay

Matching an EEF52 robot state or reset seed does not restore a historical scene.
For `e015401` (`t34_roll_ball_through_gate`), an additional initial-state bundle
and the public expert commands are included:

```bash
python -m handson.replay --episode e015401 --check
python -m handson.replay --episode e015401 --output outputs/e015401
```

See [expert replay](docs/expert-replay.md) for the tested scope, initialization
data, and differences between the historical and current task versions. This
entry restores state only before action execution and does not produce a policy
benchmark score. A second bundled example, `e013673`, distinguishes public
EEF52 replay from recovered motor-target replay; see the same guide for its
commands and measured limitations. Other episodes are not yet bundled.

The [alignment audit](docs/trajectory-alignment.md) separates task startup,
paper-source bindings and historical expert replay. To inspect the pinned public
dataset's episode/source mapping without starting the simulator:

```bash
python -m handson.replay.provenance --episode e015401
```

## ✅ Task acceptance

`taskdev/` contains the fail-closed contract used to accept each task.  Every
task report must pass all nine checks — `schema`, `assets`, `reachability`,
`contact`, `reset`, `success`, `camera`, `stability`, `collection` — with
measured evidence, or the task is rejected.

## 🏆 Leaderboard

The [interactive leaderboard](https://llltttwww.github.io/HandsOn-website/leaderboard.html) ranks every entry by Core-50, Transfer-16
and the 66-task overall average, with each model's organization, type and
protocol; [docs/leaderboard.md](docs/leaderboard.md) keeps a Markdown copy of the ranking.
Per-task results and protocols are available for
[GPT-6](docs/gpt6-results.md), [GPT-6.2 Astra](docs/gpt62-astra-results.md),
[GPT-6.3 Astra](docs/gpt63-astra-results.md) and
[Fable 5.2](docs/fable52-results.md).

To submit your own results, run the `handson-eval-v1.2` trials with
`python -m handson.evaluation.suite` and open a pull request; the
[submission guide](leaderboard/README.md) covers tracks, rules, release
requirements and review. The [agent rules](leaderboard/README.md#agent-rules)
cover prompts, skills, object priors and memory for Multi-task and Zero-shot agents.

## 📊 Results

Over 40,000 Core-50 episodes across diffusion policies, vision-language-action
models, and world-action models, the best of eight multi-task checkpoints
reaches **29.1% task-macro success**.  Success is 35–51% for pushing,
articulation, and pick-and-place but only 2–3% for tool use and precision
fitting.  Transfer-16 shows the largest remaining headroom.

The study also evaluates **GPT-6 with `move_eef`**, without HandsOn
demonstrations or finetuning: **26/500 (5.2%)** on Core-50 and **3/160 (1.9%)**
on Transfer-16, or **29/660 (4.4%)** overall. Each of the 66 tasks contributes
ten trials, reflecting API-cost and wall-clock evaluation-time budgets.
The prompted controller has a different observation and interaction budget
from the trained policies. Its qualitative traces suggest task-level planning
strategies, while the minimal palm-and-finger interface leaves substantial
execution challenges. See the [GPT-6 results and protocol](docs/gpt6-results.md)
for per-task outcomes, measured diagnostics, and comparison limits.

To reproduce Table 6 ordered progress from Transfer-16 control-step logs, use the
[offline scorer, stage definitions, and example](tools/transfer16_progress/).

These numbers come from the manuscript's evaluation.  Reproducing them end to
end additionally requires the policy checkpoints, which are **not** distributed
with this repository; see the manuscript for the training recipe.  The environments, protocol data and success predicates are packaged here.
Runtime diagnostics and a trained checkpoint evaluation are separate checks;
matching a manuscript score also requires its checkpoint, seed/goal selection
and language protocol.

## 🔬 Reproducibility

| Artifact | Where |
|---|---|
| Environments, task definitions, success predicates | this repository |
| Evaluation configs | `configs/multi_task/*.yaml` |
| GPT-6 660-trial results | [Protocol and results](docs/gpt6-results.md), [JSON](docs/results/gpt6-results-20261019.json) |
| GPT-6.2 Astra 660-trial results | [Protocol and results](docs/gpt62-astra-results.md), [JSON](docs/results/gpt62-astra-call100.json) |
| GPT-6.3 Astra 660-trial results | [Protocol and results](docs/gpt63-astra-results.md), [JSON](docs/results/gpt63-astra-call100.json) |
| Fable 5.2 call-100 results | [Protocol and results](docs/fable52-results.md), [JSON](docs/results/fable52-call100.json) |
| Task acceptance evidence | `taskdev/tasks/*/validation_report.yaml` |
| PhysX demonstration dataset | [Hugging Face](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets) |
| Newton + Wuji2 demonstration dataset | [10,000 raw trajectories](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_wuji2) · [rendering method](docs/newton-wuji2-dataset.md) |
| Newton + Sharpa Wave W02 demonstration dataset | [10,000 raw trajectories](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/main/newton_sharpa_w02) · [visual replay and coverage](scripts/newton_sharpa_w02/README.md) |
| Policy checkpoints | not redistributed; see the manuscript |

Determinism: seed-only evaluation uses `--seed` for native reset-layout sampling.
An integer seed alone does not specify the historical model-specific goal,
instruction or trial-index-dependent task setting. `--paper-trial` restores those
archived inputs for Core-50. Simulator/driver differences and native reset
rejection must still be recorded; the evaluator does not automatically replace
an archived reset candidate.

## 🤝 Contributing

Issues and pull requests are welcome.  For a new task, `taskdev/` defines the
acceptance contract a task must satisfy — see `taskdev/schema/` for the
manifest schema and `taskdev/templates/` for the starting documents.
Leaderboard results are submitted as pull requests under
`leaderboard/submissions/`; see the [submission guide](leaderboard/README.md).

## 🙏 Acknowledgements

HandsOn is built on NVIDIA Isaac Sim and Isaac Lab.  HandsOn incorporates selected
task designs and assets from [DexJoCo](https://github.com/brave-eai/dexjoco) and
[DexVerse](https://github.com/ycyao216/DexVerse).  Detailed attribution and
adaptations are documented in the paper appendix and [repository notices](NOTICE).
Robot descriptions, manufacturer sources and license notices are listed in
[robot assets and attribution](docs/robot-assets.md).

## ⚖️ License

MIT — see [LICENSE](LICENSE).  Third-party components and task-design lineage
are noted in [NOTICE](NOTICE).

## 📝 Citation

```bibtex
@inproceedings{luo2027handson,
  title = {{HandsOn}: A Large-Scale Simulation Benchmark for Generalizable Dexterous Manipulation},
  author = {Luo, Tianwei and He, Yiming and Wu, Hongjin and Pan, Ting and Ren, Debin and Guo, Haorui and Yang, Junlin and Zuo, Yuxin and Kou, Zhehao and Yang, Kaisen and Lai, Zhuoqun and Ding, Yi and Yu, Jiale and Zhang, Yuchen and Qiu, Zijie and Li, Haozhan and Ding, Ning},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year = {2027},
  eprint = {2610.26765},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2610.26765}
}
```
