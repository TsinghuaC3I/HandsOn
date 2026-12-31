## What changed

<!-- One or two sentences. -->

## Type

- [ ] Bug fix
- [ ] New task
- [ ] Leaderboard submission (adds only `leaderboard/submissions/<id>/`; see `leaderboard/README.md`)
- [ ] Documentation
- [ ] Refactor (no behaviour change)

## How it was tested

<!-- Command you ran, and what you observed. If Isaac was not involved, say so. -->

<!-- Leaderboard submissions only. Include the following in the PR or link a run note.
     - Evaluator commit, immutable raw-run link, evaluator and policy launch commands
       (including wrappers, resume commands and options, with credentials removed).
     - SPP, renders per view at initial and later captures, and how each seed starts
       its Kit worker. Disclose any overrides, retries and changes to archived files.
     - Evaluated checkpoint identifier and how to verify it against the release.
     See leaderboard/RUNTIME_REVIEW.md. Keep the three-file submission layout. -->

## Checklist

- [ ] `python -m pytest` passes (or I explain which tests could not run)
- [ ] If a task changed, its `taskdev/` validation report is updated
- [ ] If assets were added, they carry their own license next to the asset
