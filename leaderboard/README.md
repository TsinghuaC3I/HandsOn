# Submitting to the HandsOn leaderboard

The [HandsOn leaderboard](../docs/leaderboard.md) accepts results from any team.
A new run uses **`handson-eval-v1.2`**. The submission is
sent as a pull request. The table shows who produced each score:

| Evaluated by | Meaning |
| --- | --- |
| **HandsOn team** | Evaluated by the maintainers (paper models, GPT-6, GPT-6.2 Astra, GPT-6.3 Astra, Fable 5.2). |
| **Submitting team** (for example, GigaAI Team) | Run by its authors with the released evaluator, checked by CI and reviewed by the maintainers. Ranked with the other entries. |

Listed systems release their code, weights and a technical report (see
[rules](#rules)), so anyone can rerun them.

## Tracks

| Track | System | Planned trials | Score |
| --- | --- | --- | --- |
| `multi_task` | One checkpoint and one inference procedure for all 66 tasks | Core-50 × 100, Transfer-16 × 50 (5,800) | Core-50, Transfer-16, Overall |
| `single_task` | One checkpoint per Core-50 task | Core-50 × 100 (5,000) | Core-50 only |
| `zero_shot` | No HandsOn demonstrations or finetuning (e.g. prompted foundation-model agents) | 66 tasks × 10 (660) | Core-50, Transfer-16, Overall |

`Agent` is a model type in `model.type`. For an agent evaluated on all 66
tasks, choose `multi_task` or `zero_shot` and follow the
[agent rules](#agent-rules) below.

Core-50 and Transfer-16 are task-macro success rates. Overall is the 66-task
macro mean, `(50 × Core + 16 × Transfer) / 66`. Trial counts match the
paper protocol, so `multi_task` entries can be compared with the paper models.
Planned trials without a scored outcome count as failures.

## Protocol `handson-eval-v1.2`

HandsOn major versions follow dataset generations. The v1 series uses the PhysX/Wuji1 data. The v2 designation is reserved for the Newton/Wuji2 benchmark.

**Evaluator version.** [HandsOn v1.2](../docs/releases/v1.2.md) corrects the T17 instructions and records both hands' lid contacts in Comb03. Start from a clean checkout and a fresh output directory. Use the matching policy server and rebuild FastWAM or Motus text caches for T17. Keep the packaged prompts unchanged.

Use the `v1.2` tag for the original release. [Measured state history](../docs/custom_policy_integration.md#measured-state-history) was added after that release. To enable it, use a commit on `main` where `python -m handson.evaluation --help` lists both `--state-history-frames` and `--state-history-stride`. The submission protocol remains `handson-eval-v1.2`.

The suite still checks [v1.1](../docs/releases/v1.1.md) and earlier `handson-eval-v1` submissions against their original files. To reproduce a score, use the evaluator commit in its summary. Use the original checkout to resume an old run. Keep shards, retries and summaries within one protocol.

The leaderboard labels historical scores from before the fixes **v1.0**. For submissions, the *HandsOn version* column uses the evaluator commits in `summary.json`. **Interim** indicates a revision with only some of a release’s fixes. **Mixed** indicates that the run spans multiple versions. The model's own version stays in its name.

- **Evaluator.** `python -m handson.evaluation`, run from a clean git checkout
  of this repository. It uses PhysX, 30 Hz actions, the packaged 3×P75 time
  budgets, the native task checkers and the three-camera EEF52 interface from
  [the policy contract](../docs/custom_policy_integration.md).
  - The suite records every evaluator commit used in a run and the hashes of
    the files that define seeds, settings, language, budgets and cameras.
    Those files are fixed separately for each protocol.
- **Candidate seeds.** Every task has one public, ordered list of candidates.
  The seed namespace stays fixed at `handson-eval-v1` across both protocols.
  Candidate `i` has the seed `sha256(["handson-eval-v1", "public", task, i])`.
  - The seed selects the task setting, reset layout, camera jitter, goal and instruction.
  - `python -m handson.evaluation.suite manifest --track <track>` prints the list.
- **Trials.** A task's trials are its first candidates in list order whose
  reset succeeds. When the native reset rejects a candidate before the policy
  acts (`RecordingOriginStabilityError`, for example a settling timeout or a
  reset drift limit), the suite skips it and the next candidate takes the trial
  slot. A task may examine up to twice its planned trials.
  - Reset outcomes can differ between GPUs, drivers and simulator builds, so two
    runs may accept slightly different seeds. Each skipped candidate stays in
    `results.jsonl` with its reason and evidence, and is not scored.
  - A skip is decided before the policy receives an observation. Errors after
    the reset are never skipped.
- **Scored attempt.** Each trial is scored on its first completed attempt.
  - Errors (an evaluator crash, a lost policy connection) are retried, at most
    three attempts per evaluator commit by default. A completed or skipped
    candidate is never run again.
  - Every attempt stays in the run directory and must be included in the
    uploaded artifacts.
- **T10 Lift Carton.** In v1.1 the evaluator disables the pre-grasp wrist
  lift guard and the bilateral motion and pressure guards by default.
  Earlier versions could limit upward wrist motion before a bilateral grasp.

## Rules

1. **One fixed system.** The same checkpoint, code and inference settings run
   every trial of a track. The exception is `single_task`, where each task has
   its own checkpoint. Do not route between policies by task.
2. **No task identity or seed in the policy.** The websocket transport sends
   only images, measured state and the instruction. The HTTP transport also
   sends the task identifier and seed, for the paper models' language binding.
   Submissions must not use either to choose checkpoints, code, prompts or actions.
3. **Transfer-16 is evaluation-only.** No Transfer-16 demonstrations, rollouts
   or evaluation feedback may be used for training, tuning or model selection.
   This applies to every track.
4. **No evaluation feedback.** Do not train, tune, select checkpoints or edit
   prompts using outcomes of evaluation trials. Do not collect or generate
   training data at the published candidate seeds. Do not rerun a completed
   trial, or skip a candidate, to get a better outcome.
5. **Policy inputs only.** The policy and its adapters may use only the three
   RGB views, measured 52-D state and instruction as observations. Do not read
   simulator ground truth, checker state or files written by the evaluator.
   Do not modify the evaluator, budgets or success checks. See
   [camera calibration](#camera-calibration) for coordinate conversions.
6. **`zero_shot` track.** This track excludes HandsOn training data.
   - Generic system prompts and harnesses must be identical for all tasks.
     Task-specific prompts, scripts, waypoints or skill code are not allowed.
     See the [agent rules](#agent-rules) for planning within an episode.
   - Each episode starts from the same frozen system with empty episode memory.
   - Report the model-call budget in `interface.max_model_calls_per_trial`, and
     include the call logs in the artifacts.
7. **Disclosure and release.** Declare training data, external robot data and
   the pretrained initialization in `metadata.yaml`. A listed entry links to
   - a paper or technical report describing the method,
   - public inference and deployment code (training code if released),
   - the evaluated weights; if they are finetuned from a pretrained model,
     those pretrained weights must be public too,
   - the raw run directories.

   Prompted foundation models accessed through an API link the pinned model
   version and the public harness and prompts instead of weights.

The maintainers may mark, move or remove entries that do not follow these
rules, and will state the reason in the pull request.

### Agent rules

These rules apply to agents in both `multi_task` and `zero_shot`, including
their prompts, code, tools, skill libraries, memory and retrieval systems.
**Share general skills across tasks. Let the agent plan the specific solution
during the episode.**

| Topic | Allowed | Prohibited |
| --- | --- | --- |
| Custom prompts | One fixed prompt supplementing the official instruction with information about the robot, tools or general manipulation techniques. | Hints or step-by-step solutions prepared for individual HandsOn tasks, even if every task receives the same collection of hints. |
| Skills and plans | Reusable skills such as grasping and placing. The agent may choose and combine them using the current instruction, three RGB views and measured state. | Task-specific scripts, skill sequences, waypoints or trajectories prepared in advance, manually or automatically. This includes retrieving a prepared solution by matching the instruction or recognizing an object. |
| Object sizes and shapes | General knowledge, such as a rough diameter of 250 mm for a typical dinner plate, or an estimate from the current observations. | Object dimensions, geometry or grasp points extracted from HandsOn simulation assets and encoded in prompts, code or lookup tables. |

**Training and evaluation.** A `multi_task` model may learn task knowledge
and object properties from permitted training data. The `zero_shot` track
excludes HandsOn training data. Transfer-16 remains evaluation-only in both.
The [camera calibration rules](#camera-calibration) still apply.

**Memory and feedback.** Start each episode with the same frozen system and
empty episode memory. The agent may revise its plan after a failed grasp
within that episode. Do not carry plans, observations or lessons into another
episode, or use evaluation results to tune prompts, tools, skills or models.

**What to release.** Use the existing `links.code` entry to share the
evaluated system prompts, prompt templates, inference code, tools, reusable
skills and configuration. Document manually supplied priors and their
sources in the linked code or technical report. For `zero_shot`, also report
the model-call budget and include the call logs as required by rule 6.

### Camera calibration

Policies may work in camera coordinates. The following rules apply to all
tracks, including adapters that only convert poses between coordinate frames.

- **Fixed calibration.** You may use the
  [public nominal calibration](../handson/handson/evaluation/camera_contract.json)
  across all tasks and episodes.
- **Estimated calibration.** You may estimate camera poses from the permitted
  observations in the current episode.
- **Simulator calibration.** The evaluator does not provide the actual
  per-episode extrinsics through the policy interface. Do not read them from
  the simulator or evaluator files such as `camera_initial_000.json`, or
  reconstruct them from task IDs, seeds or other evaluation metadata.

See the [main-camera conversion example](../docs/custom_policy_integration.md#camera-frame-policies)
for converting measured world poses and returning absolute world-frame EEF52 targets.

## How to submit

1. **Install the evaluator.** Follow [installation](../docs/installation.md) in
   a git checkout of this repository, with `git` on `PATH` (the suite records
   the commit). Do not modify anything under `handson/`. If the GPU machines
   have no `git`, pack the commit where git is available and unpack it there;
   the suite then verifies every file against the packed `HANDSON_SOURCE.json`:

   ```bash
   python -m handson.evaluation.suite export-source --commit <sha> --output handson-<sha>.tar.gz
   ```
2. **Serve your policy.** Run an OpenPI websocket or HTTP policy server that
   returns `(horizon, 52)` physical EEF52 actions; see
   [policy integration](../docs/custom_policy_integration.md). Put a checkpoint
   identity in the server metadata and pass it as `--policy-metadata`.
3. **Run the track.** The run is resumable: rerun the same command after an
   interruption. Use `--shard i/n` (it splits whole tasks) with one output
   directory per machine, and `--dry-run` to print the evaluator commands.
   `--previous <run> ...` reads earlier run directories of the same track, for
   example shards from another machine, and does not rerun their completed or
   skipped candidates.

   ```bash
   python -m handson.evaluation.suite run --track multi_task --output runs/my-model \
       --gpus 0,1,2,3 --per-gpu 1 \
       -- --host 127.0.0.1 --port 8000 --policy-metadata expected.json
   ```

   Arguments after `--` go to `python -m handson.evaluation`, for example
   `--action-horizon 16 --render-stride 16` or `--policy-url ...`. The suite
   sets `--task`, `--seed` and `--output` itself. To include
   [measured state history](../docs/custom_policy_integration.md#measured-state-history),
   pass `--state-history-frames 31 --state-history-stride 1` after `--` for
   the latest 31 measurements at control rate.
4. **Summarize.** Pick a submission id `YYYYMMDD_<team>_<model>` (lowercase).
   This command writes `results.jsonl` (one row per planned trial) and
   `summary.json` (scores with 95% intervals):

   ```bash
   python -m handson.evaluation.suite summarize runs/my-model \
       --out leaderboard/submissions/20261201_mylab_my-model
   ```

5. **Upload the raw evidence.** Upload the run directories to a public
   location such as a Hugging Face dataset, and put the URL in
   `links.artifacts`.
   - Include for every attempt: `SUITE.json`, `MANIFEST.jsonl`, and each
     `attempt_NN/` with its `console.txt`, `ATTEMPT.json` and `episode/`
     (`RESULT.json`, `JOB.json`, `PROMPT.json`, `steps.jsonl`, the three `.mp4`
     videos, …).
   - `input_*.npz` request dumps and `scene-cache/` may be left out. The suite
     deletes `scene-cache/` after each completed episode, which leaves about
     20–25 MB per episode at the default render stride (roughly 130 GB for
     `multi_task`).
   - In the PR or a linked run note, include the archive revision, launch
     commands and wrappers, rendering settings, worker lifecycle and checkpoint
     identity described in the [runtime review](RUNTIME_REVIEW.md).
6. **Describe the system.** Copy [`templates/metadata.yaml`](templates/metadata.yaml)
   into the submission directory and fill it in. Keep its keys: fields that
   are not in the template are rejected. `parameters_billion`, `hardware`,
   `notes` and, outside `zero_shot`, `max_model_calls_per_trial` may be omitted.
   If you enabled state history, copy `state_history_frames` and
   `state_history_stride` from the `execution` section of `summary.json`
   into `interface`. Omit both keys for runs that use only the current state,
   including older receipts.
7. **Check and open a pull request.** Run the check below, then open a pull
   request that adds only `leaderboard/submissions/<id>/`, holding exactly
   `metadata.yaml`, `results.jsonl` and `summary.json`. CI runs the same
   check, and on pull requests it also rejects changes to any other file,
   including files placed directly in `leaderboard/submissions/`. After review
   and merging, the maintainers rebuild the published table, and the entry
   appears in the ranking under the submitting team's name.

   ```bash
   python -m handson.evaluation.suite check leaderboard/submissions/<id> --git-repo . --git-ref origin/main
   ```

   It confirms all of the following:
   - the directory is named `YYYYMMDD_<team>_<model>` with a real date and
     holds only the three files;
   - each task examined its candidates in list order, skipped only reset
     rejections, and every planned trial has a scored outcome;
   - every row has the fields and types the suite writes (40-character
     commits, SHA-256 digests, booleans for outcomes, no episode fields on a
     skipped candidate);
   - the scores recompute from the rows;
   - one execution setting was used throughout;
   - every evaluator commit is on `main` and the protocol files are unmodified;
   - the metadata follows the template exactly, with the documented types, and
     links the report, code, weights and artifacts.

   The check covers the submitted files. It does not download the artifacts or
   the weights; the maintainers' review below covers those.

## Review

Before merging a submission, complete the [runtime review](RUNTIME_REVIEW.md)
against the PR head and pinned raw runs. The CI artifact lists the scored
attempts to inspect. Resolve missing or contradictory evidence before ranking.
Repeat the review when the submission or raw runs change.

The maintainers review the metadata, released links, raw artifacts and
skipped candidates before merging. For agents, reviewers also check the
released prompts, skills and sources of priors against the
[agent rules](#agent-rules). Tasks that skip unusually many candidates
are re-checked by running the same seeds without a
policy (`python -m handson.evaluation --task <task> --seed <seed> --diagnostic-steps 90`).

We aim to review, merge and publish a complete pull request within 2–3
business days after CI passes and the linked artifacts are accessible. If a
review needs longer, for example to recheck reset rejections, we say so on the
pull request with the expected date. After merging, the maintainers run
`python tools/build_leaderboard.py` and publish the updated table on the
[leaderboard page](https://llltttwww.github.io/HandsOn-website/leaderboard.html).

The maintainers may rerun any listed system from its released code and
weights. They may add a note to an entry in [`annotations.json`](annotations.json),
which stars it in the table, take it out of the ranking or remove it, and state
the reason in a pull request.

## Runs started before the candidate rule

Run directories started with an earlier evaluator commit keep their layout:
trial `i` there is candidate `i`. Rerun the same `suite run` command with the
current commit. Completed trials are kept, reset rejections are skipped and
replaced by the next candidates, and trials that ended in an error (for
example the earlier T10 first-command check) are rerun.

## Licence

Submitted `metadata.yaml`, `results.jsonl` and `summary.json` are published in
this repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Uploaded artifacts stay under their owners' licence, but must remain publicly
readable while the entry is listed.
