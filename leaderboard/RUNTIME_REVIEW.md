# Reviewing raw leaderboard runs

Use this checklist for every new or revised leaderboard submission. The
[submission rules](README.md#rules) apply to both the evaluator and any wrapper
that changes its behavior at runtime. A successful CI run checks the three
submitted files. A maintainer reviews the actual run before merging.

## What to include in the PR

Share a pinned link to the raw runs and the exact commands used to start the
suite and policy server, including wrappers, overrides and resume settings.
Remove credentials. Identify the evaluator commit, policy code revision,
evaluated checkpoint or API version, and any conversion to the public weights.
Describe changes to archived files and provide a digest mapping if needed.
Keep these details in the PR or a linked run note. The submission directory
still contains exactly three files.

For HandsOn v1.0, v1.1 and v1.2, use the stock settings throughout the run.

| Check | Expected behavior |
| --- | --- |
| [Path tracing](../handson/handson/sim/isaaclab/default_appearance.py) | 32 samples per pixel (SPP), including after initialization |
| [Capture](../handson/handson/evaluation/cameras.py) | Six render calls per view at the initial, intermediate and terminal captures, 18 across three views |
| [Worker lifecycle](../handson/handson/evaluation/suite.py) | One fresh Isaac Sim worker per attempt, including retries. The policy server may stay up with episode state reset. |

The supported `--render-stride` controls how many action steps elapse between
scheduled captures. It does not change the number of renders per capture.
Policy-side resizing of the original RGB views is allowed. Contact maintainers
before running a full evaluation if a proposed optimization changes the above.

## Review a submission

1. Use Python 3.11 and the CPU dependencies from [Contributing](../CONTRIBUTING.md#development)
   to match CI rounding. Pin the PR head and artifact revision. Check the evaluator commits against
   the released source. Run the [submission check](README.md#how-to-submit)
   and follow up on reset warnings, retries and incomplete attempts as usual.
2. Download the `runtime-review-<head>` artifact from the leaderboard workflow
   or generate the same plan below. It lists the first and last **scored**
   candidates per task and exactly which attempt to read. For a multi-task
   submission this covers 132 episodes across 66 tasks. Include additional
   shards, evaluator commits and retries if the plan misses them. Use
   `--all` with the full archive when practical or if a discrepancy warrants
   broader inspection.
3. Use trusted review code and treat the submitted files as data. Inspect
   unpacked runs in an isolated directory. Do not run submitted scripts or
   follow external links from within an archive. Pass each root containing
   `SUITE.json` and `trials/` (or `runs/`) as a separate argument.

```bash
submission='leaderboard/submissions/<id>'
python tools/review_leaderboard_runtime.py "$submission" --plan > plan.json
python tools/review_leaderboard_runtime.py "$submission" --runs /path/to/run-1 /path/to/run-2 > review.json
```

The tool compares the submitted attempt, seed, evaluator commit, result hash,
outcome, steps and execution settings against raw files. It checks the room
profile, the initial and final camera records, and scans the console for worker
startup, renderer overrides and unexpected capture counts. It reports missing
or ambiguous evidence and exits nonzero on findings. For repackaged receipts
or a nonstandard layout, reconcile the originals and document the mapping.
A finding requests investigation and does not establish intent.

## Before merging

- Inspect launch and resume scripts for runtime patches. Compare the worker
  startup logs across seeds, checking separate Kit launches, identifiers and
  timestamps where available. A scene reset alone cannot establish process
  isolation.
- Compare `RENDERING.json` and both camera receipts with the console and any
  per-capture logs. A declared SPP value can predate an override. The stock
  camera code writes a constant `renders_per_view` and normally saves receipts
  only at the first and last captures. Record which calls were actually logged.
  Never infer full per-frame coverage from those receipts alone.
- Check that the adapter uses only allowed inputs, independent policy randomness
  and [permitted calibration](README.md#camera-calibration). Verify the evaluated
  checkpoint against the release. Continue the other [review steps](README.md#review).
- If evidence is missing or contradictory, ask for clarification and hold the
  submission. If the evaluator was changed, request a clean rerun of the
  affected trials. A run-wide change requires a fresh full track. Do not
  select between completed runs by score.
- Record the findings on the PR. A zero exit code means the automated checks
  found no discrepancies in the supplied sample. The maintainer still decides
  whether the evidence supports inclusion. Repeat against any updated head
  or replacement artifacts.

### Review record

```text
PR head / raw archive revision / evaluator commits
CI run / results SHA-256 / sample count by suite and shard
SPP and renders per view / evidence for intermediate captures / limitations
Fresh workers across seeds / startup evidence / retries and reset rejections
Policy inputs and calibration / checkpoint identity / release mapping
Outstanding questions or decision / supporting paths and log lines
```
