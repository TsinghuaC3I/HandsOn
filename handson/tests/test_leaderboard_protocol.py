"""CPU checks for the versioned leaderboard protocols, suite runner and submission validator."""
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from handson.evaluation import leaderboard as lb
from handson.evaluation import suite
from handson.tasks import language

REPO = Path(__file__).resolve().parents[2]
IDENTITY = dict(protocol=lb.PROTOCOL, git_commit="0" * 40, git_dirty=False,
                protocol_files=dict(lb.PROTOCOL_FILE_SHA256))
NEWER = dict(IDENTITY, git_commit="1" * 40)
EXECUTION = dict(transport="openpi_websocket", action_horizon=30, history_frames=1, history_stride=30)
T01, T24 = "t01_align_blocks_in_midair", "t24_place_ball_in_bowl"


def test_public_candidates_are_frozen():
    rows = lb.catalog()
    assert len(rows) == 66
    assert sum(split == "core" for _, split in rows) == 50
    assert lb.public_universe_sha256() == lb.PUBLIC_UNIVERSE_SHA256
    plans = {track: lb.manifest(track) for track in lb.TRACKS}
    assert {track: sum(p["trials"] for p in rows) for track, rows in plans.items()} == dict(
        multi_task=5800, single_task=5000, zero_shot=660)
    assert all(p["max_candidates"] == 2 * p["trials"] for rows in plans.values() for p in rows)
    assert lb.public_seed(T01, 0) == 229608639
    # Every track draws from one candidate list per task; seeds never repeat within a task.
    stream = {}
    for row in lb.candidates("multi_task"):
        stream.setdefault(row["task"], []).append(row["seed"])
    assert all(len(set(seeds)) == len(seeds) for seeds in stream.values())
    small = {(r["task"], r["candidate"]): r["seed"] for r in lb.candidates("zero_shot")}
    assert all(stream[task][i] == seed for (task, i), seed in small.items())
    assert all(0 <= seed <= lb.SEED_MASK for seeds in stream.values() for seed in seeds)


def test_protocol_files_match_the_frozen_hashes():
    assert lb.protocol_file_hashes() == lb.PROTOCOL_FILE_SHA256


def _attempt_record(attempt, task, candidate, commit=None, code=0):
    data = dict(task=task, candidate=candidate, seed=lb.public_seed(task, candidate), gpu=None,
                exit_code=code, wall_seconds=1.0, finished_utc="2026-12-01T00:00:00+00:00")
    if commit:
        data["evaluator_commit"] = commit
    (attempt / "ATTEMPT.json").write_text(json.dumps(data))


def _episode(attempt, task, candidate, success, *, formal=True, commit=None):
    folder = attempt / "episode"
    folder.mkdir(parents=True)
    result = dict(task=task, seed=lb.public_seed(task, candidate), steps=300, success=success,
                  stop_reason="native_terminated" if success else "native_horizon",
                  complete_evaluation_episode=True, counts_as_formal_trial=formal, physics_backend="physx",
                  paper_physics_protocol=True, protocol="handson_native_eef52", diagnostic_only=False,
                  paper_variant=None)
    (folder / "RECORDING_ORIGIN.json").write_text("{}")
    (folder / "RESULT.json").write_text(json.dumps(result))
    goal = language.bank()["tasks"][task]["goals"][0]["values"]
    receipt = dict(language.sample(task, goal, result["seed"]), goal=goal)
    probe = dict(EXECUTION, prompt=receipt["prompt"])
    (folder / "JOB.json").write_text(json.dumps(dict(policy_probe=probe, benchmark=dict(render_stride=30))))
    (folder / "PROMPT.json").write_text(json.dumps(receipt))
    (folder / "policy_000").mkdir()
    (folder / "policy_000" / "PROTOCOL.json").write_text(json.dumps(dict(prompt=receipt["prompt"])))
    _attempt_record(attempt, task, candidate, commit)


def _rejected(attempt, task, candidate, phase="stability_timeout", commit=None):
    folder = attempt / "episode"
    folder.mkdir(parents=True)
    (folder / "ERROR.json").write_text(json.dumps(dict(
        error="RecordingOriginStabilityError('Recording origin did not settle')", counts_as_model_failure=False,
        diagnostics=dict(failure_phase=phase))))
    _attempt_record(attempt, task, candidate, commit, code=1)


def _error(attempt, task, candidate, message="RuntimeError('Native high-level command readback changed')",
           commit=None, origin=True):
    folder = attempt / "episode"
    folder.mkdir(parents=True)
    if origin:
        (folder / "RECORDING_ORIGIN.json").write_text("{}")
    (folder / "ERROR.json").write_text(json.dumps(dict(error=message, counts_as_model_failure=False)))
    _attempt_record(attempt, task, candidate, commit, code=1)


def _suite_record(run, track, evaluators=(IDENTITY,)):
    plans = lb.manifest(track)
    (run / "SUITE.json").write_text(json.dumps(dict(
        schema=suite.RUN_SCHEMA, protocol=lb.PROTOCOL, track=track, manifest_sha256=lb.manifest_sha256(plans),
        evaluators=list(evaluators), evaluator_args=[])))
    (run / "MANIFEST.jsonl").write_text("".join(lb._canonical(plan) + "\n" for plan in plans))
    return plans


def _run(tmp_path, track="zero_shot", outcome=lambda task, trial: trial % 3 == 0, rejected=()):
    """A finished run: candidates in ``rejected`` fail their reset; every task fills its trials."""
    run = tmp_path / "run"
    run.mkdir()
    plans = _suite_record(run, track)
    for plan in plans:
        trial, candidate = 0, 0
        while trial < plan["trials"]:
            attempt = lb.trial_dir(run, plan["task"], candidate) / "attempt_00"
            if (plan["task"], candidate) in rejected:
                _rejected(attempt, plan["task"], candidate)
            else:
                _episode(attempt, plan["task"], candidate, outcome(plan["task"], trial))
                trial += 1
            candidate += 1
    return run, plans


def _submission(tmp_path, run, track="zero_shot"):
    out = tmp_path / "20261201_example-lab_example-model"
    results, summary = suite._summarize([run])
    out.mkdir()
    (out / "results.jsonl").write_text(lb.results_text(results))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    meta = yaml.safe_load((REPO / "leaderboard" / "templates" / "metadata.yaml").read_text())
    meta["track"] = track
    if track == "zero_shot":
        meta["training"]["handson_data"] = "none"
        meta["interface"]["max_model_calls_per_trial"] = 100
    (out / "metadata.yaml").write_text(yaml.safe_dump(meta))
    return out, summary, results


def _rows(out):
    return [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]


def _write_rows(out, rows):
    (out / "results.jsonl").write_text(lb.results_text(rows))


def test_summary_skips_reset_rejections_and_validates(tmp_path):
    rejected = {(T01, 1), (T01, 4), (T24, 0)}
    run, _ = _run(tmp_path, rejected=rejected)
    # One trial needed a retry after an error.
    folder = lb.trial_dir(run, T24, 5)
    shutil.move(folder / "attempt_00", folder / "attempt_01")
    _error(folder / "attempt_00", T24, 5, "RuntimeError('lost policy connection')")
    out, summary, results = _submission(tmp_path, run)
    assert summary["counts"] == dict(planned=660, scored=660, invalid=0, missing=0, reset_rejected=3,
                                     successes=66 * 4, retried_trials=1, attempts=664)
    assert summary["execution"] == dict(EXECUTION, render_stride=30) and summary["consistent_execution"]
    assert summary["evaluators"] == [IDENTITY]
    # Each task scores trials 0, 3, 6, 9 of ten; skipped candidates do not enter the rate.
    assert summary["suites"]["core"]["percent"] == 40.0 and summary["overall"]["percent"] == 40.0
    t01 = [row for row in results if row["task"] == T01]
    assert [row["candidate"] for row in t01] == list(range(12))
    assert [row["trial"] for row in t01] == [0, None, 1, 2, None, 3, 4, 5, 6, 7, 8, 9]
    skipped = t01[1]
    assert skipped["status"] == lb.SKIPPED and "stability_timeout" in skipped["reason"]
    assert skipped["seed"] == lb.public_seed(T01, 1) and skipped["evaluator_commit"] == IDENTITY["git_commit"]
    task = next(row for row in summary["tasks"] if row["task"] == T01)
    assert task["planned"] == 10 and task["reset_rejected"] == 2
    retried = next(row for row in results if row["task"] == T24 and row["candidate"] == 5)
    assert retried["scored_attempt"] == "attempt_01" and retried["attempts"] == 2
    report = lb.validate_submission(out)
    assert report["errors"] == [] and report["warnings"] == []


def test_state_history_round_trips_and_must_match_metadata(tmp_path, monkeypatch):
    monkeypatch.setitem(lb.TRACKS["zero_shot"], "trials", dict(core=1, transfer=1))
    history = dict(state_history_frames=7, state_history_stride=8)
    for key, value in history.items():
        monkeypatch.setitem(EXECUTION, key, value)
    run, _ = _run(tmp_path)
    out, summary, rows = _submission(tmp_path, run)
    assert summary["execution"] == rows[0]["execution"] == dict(EXECUTION, render_stride=30)
    assert any("interface.state_history_frames" in e for e in lb.validate_submission(out)["errors"])
    path = out / "metadata.yaml"
    meta = yaml.safe_load(path.read_text())
    meta["interface"].update(history)
    path.write_text(yaml.safe_dump(meta))
    assert lb.validate_submission(out)["errors"] == []
    meta["interface"]["state_history_stride"] = 9
    path.write_text(yaml.safe_dump(meta))
    assert any("interface.state_history_stride" in e for e in lb.validate_submission(out)["errors"])
    rows[0]["execution"]["state_history_stride"] = 9
    assert not lb.build_summary(rows, "zero_shot", [IDENTITY])["consistent_execution"]


def test_validator_rejects_tampering(tmp_path):
    run, _ = _run(tmp_path, rejected={(T01, 2)})
    out, summary, rows = _submission(tmp_path, run)

    def errors(new_rows=None, new_summary=None):
        _write_rows(out, rows if new_rows is None else new_rows)
        (out / "summary.json").write_text(json.dumps(summary if new_summary is None else new_summary))
        return lb.validate_submission(out)["errors"]

    flipped = [dict(row) for row in rows]
    flipped[0]["success"] = not flipped[0]["success"]
    assert any("does not match" in e for e in errors(flipped))
    # Dropping a skipped candidate leaves a gap in the candidate order.
    assert any("without gaps" in e for e in errors([row for row in rows if row["status"] != lb.SKIPPED]))
    # A failed trial cannot be relabelled as a reset rejection.
    relabelled = [dict(row) for row in rows]
    victim = next(row for row in relabelled if row["task"] == T24 and row["success"] is False)
    victim.update(status=lb.SKIPPED, trial=None, success=None)
    assert any("numbered" in e for e in errors(relabelled))
    reseeded = [dict(row) for row in rows]
    reseeded[0]["seed"] += 1
    assert any("expected" in e for e in errors(reseeded))
    assert any("no rows" in e for e in errors([row for row in rows if row["task"] != T24]))
    errors()
    meta = yaml.safe_load((out / "metadata.yaml").read_text())
    meta["interface"]["uses_task_identifier"] = True
    meta["training"]["handson_data"] = "Core-50"
    meta["links"]["checkpoint"] = "pending"
    (out / "metadata.yaml").write_text(yaml.safe_dump(meta))
    found = lb.validate_submission(out)["errors"]
    assert any("task identifier" in e for e in found) and any("zero_shot" in e for e in found)
    assert any("links.checkpoint" in e for e in found)
    dirty = dict(summary, evaluators=[dict(IDENTITY, git_dirty=True)])
    assert any("local changes" in e for e in errors(new_summary=dirty))
    unlisted = dict(summary, evaluators=[NEWER])
    assert any("not listed" in e for e in errors(new_summary=unlisted))


def test_frequent_rejections_are_flagged_for_review(tmp_path):
    run, _ = _run(tmp_path, rejected={(T01, i) for i in range(3)})
    out, _, _ = _submission(tmp_path, run)
    report = lb.validate_submission(out)
    assert report["errors"] == []
    assert len(report["warnings"]) == 1 and T01 in report["warnings"][0]


def test_submission_layout_is_strict(tmp_path):
    run, _ = _run(tmp_path)
    out, _, _ = _submission(tmp_path, run)
    assert lb.validate_submission(out)["errors"] == []
    (out / "notes.txt").write_text("extra")
    assert any("unexpected entries ['notes.txt']" in e for e in lb.validate_submission(out)["errors"])
    (out / "notes.txt").unlink()
    misdated = out.rename(tmp_path / "20261341_example-lab_example-model")
    assert any("real date" in e for e in lb.validate_submission(misdated)["errors"])
    # Files dropped directly into leaderboard/submissions are reported, not skipped.
    root = tmp_path / "submissions"
    root.mkdir()
    (root / "README.md").write_text("# Submissions\n")
    shutil.move(misdated, root / "20261201_example-lab_example-model")
    (root / "metadata.yaml").write_text("protocol: handson-eval-v1\n")
    folders, layout = lb.submission_folders(root)
    assert [p.name for p in folders] == ["20261201_example-lab_example-model"]
    assert len(layout) == 1 and layout[0].startswith("metadata.yaml is not a submission directory")


def test_metadata_follows_the_template_exactly(tmp_path):
    run, _ = _run(tmp_path)
    out, _, _ = _submission(tmp_path, run)
    template = yaml.safe_load((out / "metadata.yaml").read_text())

    def errors(change):
        meta = json.loads(json.dumps(template))
        change(meta)
        (out / "metadata.yaml").write_text(yaml.safe_dump(meta))
        return lb.validate_submission(out)["errors"]

    assert errors(lambda m: None) == []
    assert any("metadata.links.paper is not a field" in e for e in errors(lambda m: m["links"].update(paper="x")))
    assert any("metadata.extra is not a field" in e for e in errors(lambda m: m.update(extra=1)))
    # A boolean is not an integer, and a string is not a boolean.
    assert any("action_horizon" in e for e in errors(lambda m: m["interface"].update(action_horizon=True)))
    assert any("transfer16_data" in e for e in errors(lambda m: m["training"].update(transfer16_data="false")))
    assert any("contact_email" in e for e in errors(lambda m: m["submission"].update(contact_email="team")))
    assert any("distinct" in e for e in errors(lambda m: m["model"].update(type=["VLA", "VLA"])))
    assert any("parameters_billion" in e for e in errors(lambda m: m["model"].update(parameters_billion=-1)))
    assert any("must report interface.max_model_calls_per_trial" in e
               for e in errors(lambda m: m["interface"].update(max_model_calls_per_trial=None)))
    # Optional template fields may be left out.
    assert errors(lambda m: [m.pop("hardware"), m.pop("notes"), m["model"].pop("parameters_billion")]) == []


def test_result_rows_have_exact_field_types(tmp_path):
    run, _ = _run(tmp_path, rejected={(T01, 1)})
    out, summary, rows = _submission(tmp_path, run)

    def errors(index, **changes):
        changed = [dict(row) for row in rows]
        changed[index].update(changes)
        _write_rows(out, changed)
        return lb.validate_submission(out)["errors"]

    scored = next(i for i, row in enumerate(rows) if row["status"] == "scored")
    skipped = next(i for i, row in enumerate(rows) if row["status"] == lb.SKIPPED)
    assert any("candidate must be" in e for e in errors(scored, candidate="0"))
    assert any("boolean success" in e for e in errors(scored, success="true"))
    assert any("40-character" in e for e in errors(scored, evaluator_commit="abc"))
    assert any("SHA-256" in e for e in errors(scored, result_sha256=None))
    assert any("execution must have" in e for e in errors(scored, execution=dict(rows[scored]["execution"], extra=1)))
    for invalid in (dict(state_history_frames=7), dict(state_history_stride=8),
                    dict(state_history_frames=1, state_history_stride=8),
                    dict(state_history_frames=7, state_history_stride=True)):
        assert any("state_history" in e for e in errors(scored, execution=dict(rows[scored]["execution"], **invalid)))
    assert any("sets execution" in e for e in errors(skipped, execution=rows[scored]["execution"]))
    assert any("attempt_NN" in e for e in errors(skipped, scored_attempt="attempt_x"))
    _write_rows(out, rows)
    assert lb.validate_submission(out)["errors"] == []


def test_submission_pull_requests_change_one_directory():
    sub = "leaderboard/submissions"
    own = [("A", f"{sub}/20261204_team_model/{name}") for name in lb.SUBMISSION_FILES]
    assert lb.pull_request_scope_errors(own) == []
    assert lb.pull_request_scope_errors([("M", "tools/build_leaderboard.py")]) == []
    assert lb.pull_request_scope_errors([("M", f"{sub}/README.md")]) == []
    # The files of a submission added directly to leaderboard/submissions/.
    loose = [("A", f"{sub}/{name}") for name in lb.SUBMISSION_FILES]
    assert any("directly under" in e for e in lb.pull_request_scope_errors(loose))
    other = own + [("M", "leaderboard/annotations.json")]
    assert any("also changes leaderboard/annotations.json" in e for e in lb.pull_request_scope_errors(other))
    two = own + [("D", f"{sub}/20261101_other_model/summary.json")]
    assert any("not 2" in e for e in lb.pull_request_scope_errors(two))


def test_only_pre_origin_reset_errors_are_skipped(tmp_path):
    attempt = tmp_path / "trials" / T01 / "000" / "attempt_00"
    _rejected(attempt, T01, 0)
    assert lb.attempt_state(attempt) == lb.SKIPPED
    late = tmp_path / "trials" / T01 / "001" / "attempt_00"
    _error(late, T01, 1, "RecordingOriginStabilityError('late')", origin=True)
    assert lb.attempt_state(late) == "error"
    crash = tmp_path / "trials" / T01 / "002" / "attempt_00"
    _error(crash, T01, 2, "RuntimeError('Isaac Sim did not start')", origin=False)
    assert lb.attempt_state(crash) == "error"


def test_non_formal_and_missing_trials_are_not_scored(tmp_path):
    run, plans = _run(tmp_path, outcome=lambda task, trial: True)
    bounded = lb.trial_dir(run, T01, 0) / "attempt_00"
    shutil.rmtree(bounded)
    _episode(bounded, T01, 0, True, formal=False)
    shutil.rmtree(lb.trial_dir(run, T01, 1))
    results, summary = suite._summarize([run])
    t01 = [row for row in results if row["task"] == T01]
    assert t01[0]["status"] == "invalid" and "formal" in t01[0]["reason"]
    assert t01[1]["status"] == "missing"
    assert summary["counts"]["scored"] == 658
    # Unscored trials count as failures in the task's rate.
    task = next(t for t in summary["tasks"] if t["task"] == T01)
    assert task["successes"] == 8 and task["rate"] == 0.8


def test_exhausted_candidates_leave_missing_trials(tmp_path):
    run, plans = _run(tmp_path, rejected={(T01, i) for i in range(11)})
    results, summary = suite._summarize([run])
    t01 = [row for row in results if row["task"] == T01]
    # 20 candidates: 11 rejected, 9 trials filled, one trial missing.
    assert len([row for row in t01 if row["candidate"] is not None]) == 20
    assert t01[-1]["status"] == "missing" and t01[-1]["candidate"] is None and t01[-1]["trial"] == 9


def test_suite_rejects_reserved_evaluator_arguments():
    with pytest.raises(SystemExit):
        suite._passthrough(["--seed", "3"])
    with pytest.raises(SystemExit):
        suite._passthrough(["--output=elsewhere"])
    assert suite._passthrough(["--host", "10.0.0.2", "--port", "9000"]) == ["--host", "10.0.0.2", "--port", "9000"]


FAKE_EVALUATOR = """
import json, sys
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = Path(args["--output"])
task, seed = args["--task"], int(args["--seed"])
reject = set(json.loads(args["--reject"]))
flag = out.parent.parent / "fail-once"
out.mkdir(parents=True)
if seed in reject:
    (out / "ERROR.json").write_text(json.dumps(dict(error="RecordingOriginStabilityError('settling timed out')",
        diagnostics=dict(failure_phase="stability_timeout"))))
    sys.exit(1)
(out / "RECORDING_ORIGIN.json").write_text("{}")
if task == "t24_place_ball_in_bowl" and not flag.exists():
    flag.write_text("")
    (out / "ERROR.json").write_text("{}")
    sys.exit(1)
(out / "scene-cache").mkdir()
result = dict(task=task, seed=seed, steps=90, success=True, stop_reason="native_terminated",
              complete_evaluation_episode=True, counts_as_formal_trial=True, physics_backend="physx",
              paper_physics_protocol=True, protocol="handson_native_eef52", diagnostic_only=False, paper_variant=None)
(out / "RESULT.json").write_text(json.dumps(result))
receipt = json.loads(args["--receipt"])
(out / "JOB.json").write_text(json.dumps(dict(policy_probe=dict(transport="openpi_websocket", action_horizon=30,
    history_frames=1, history_stride=30, prompt=receipt["prompt"]), benchmark=dict(render_stride=30))))
(out / "PROMPT.json").write_text(json.dumps(receipt))
(out / "policy_000").mkdir()
(out / "policy_000" / "PROTOCOL.json").write_text(json.dumps(dict(prompt=receipt["prompt"])))
"""


def _fake_suite(tmp_path, monkeypatch, identity=IDENTITY, reject=()):
    fake = tmp_path / "fake_evaluator.py"
    fake.write_text(FAKE_EVALUATOR)
    monkeypatch.setattr(lb, "identify_source", lambda root=None: dict(
        git_commit=identity["git_commit"], git_dirty=False, check="git", mismatched=[]))
    monkeypatch.setattr(lb, "evaluator_identity", lambda source=None: dict(identity))
    def receipt(task, candidate):
        values = language.bank()["tasks"][task]["goals"][0]["values"]
        return json.dumps(dict(language.sample(task, values, lb.public_seed(task, candidate)), goal=values))

    seeds = json.dumps(sorted(reject))
    monkeypatch.setattr(suite.Runner, "command", lambda self, plan, candidate, attempt: [
        sys.executable, str(fake), "--task", plan["task"], "--seed", str(lb.public_seed(plan["task"], candidate)),
        "--output", str(attempt / "episode"), "--reject", seeds, "--receipt", receipt(plan["task"], candidate)])


def _attempts(run):
    return [p for p in (run / "trials").rglob("attempt_[0-9][0-9]") if p.is_dir()]


def test_runner_skips_reset_rejections_and_resumes(tmp_path, monkeypatch):
    reject = {lb.public_seed(T01, 1), lb.public_seed(T01, 10)}
    _fake_suite(tmp_path, monkeypatch, reject=reject)
    output = tmp_path / "run"
    argv = ["run", "--track", "zero_shot", "--output", str(output), "--tasks", f"{T01},{T24}",
            "--gpus", "0,1", "--per-gpu", "2"]
    suite.main(argv)
    # t01: candidates 1 and 10 are skipped, so candidates 0..11 fill ten trials.
    assert sorted(int(p.name) for p in (output / "trials" / T01).iterdir()) == list(range(12))
    plan = next(plan for plan in lb.manifest("zero_shot") if plan["task"] == T01)
    assert lb.assign(output, plan)[:2] == ([0, 2, 3, 4, 5, 6, 7, 8, 9, 11], [1, 10])
    # t24: every candidate fails once with an error, then completes on its second attempt.
    entries = sorted(p.name for p in lb.trial_dir(output, T24, 0).iterdir())
    assert entries == ["attempt_00", "attempt_01", "fail-once"]
    complete = [p for p in _attempts(output) if lb.attempt_complete(p)]
    assert len(_attempts(output)) == 12 + 20 and len(complete) == 20
    assert not any((p / "episode" / "scene-cache").exists() for p in complete)
    record = json.loads((lb.trial_dir(output, T01, 1) / "attempt_00" / "ATTEMPT.json").read_text())
    assert record["evaluator_commit"] == IDENTITY["git_commit"] and record["gpu"] in ("0", "1")
    # Resuming runs nothing new; different evaluator arguments are refused.
    suite.main(argv)
    assert len(_attempts(output)) == 32
    with pytest.raises(SystemExit):
        suite.main(argv + ["--", "--port", "9001"])
    # Another directory that reads this one has nothing left to run for these tasks.
    other = tmp_path / "other"
    suite.main(["run", "--track", "zero_shot", "--output", str(other), "--previous", str(output),
                "--tasks", f"{T01},{T24}"])
    assert not (other / "trials").exists()


def test_a_run_started_with_fixed_trials_resumes_with_a_new_commit(tmp_path, monkeypatch):
    """A directory written before candidate skipping: trial i is candidate i."""
    output = tmp_path / "run"
    output.mkdir()
    plans = lb.manifest("zero_shot")
    (output / "SUITE.json").write_text(json.dumps(dict(
        schema="handson_suite_run_v1", protocol=lb.PROTOCOL, track="zero_shot", set="public",
        manifest_sha256="0" * 64, evaluator=IDENTITY, evaluator_args=[])))
    (output / "MANIFEST.jsonl").write_text("{}\n")
    # Old commit: candidate 0 completed, candidate 1 reset-rejected, candidate 2 failed three times.
    _episode(lb.trial_dir(output, T01, 0) / "attempt_00", T01, 0, False)
    _rejected(lb.trial_dir(output, T01, 1) / "attempt_00", T01, 1)
    for i in range(3):
        _error(lb.trial_dir(output, T01, 2) / f"attempt_{i:02d}", T01, 2)
    _fake_suite(tmp_path, monkeypatch, identity=NEWER)
    suite.main(["run", "--track", "zero_shot", "--output", str(output), "--tasks", T01])
    record = json.loads((output / "SUITE.json").read_text())
    assert record["schema"] == suite.RUN_SCHEMA and [e["git_commit"] for e in record["evaluators"]] == [
        IDENTITY["git_commit"], NEWER["git_commit"]]
    assert (output / "MANIFEST.trials-v1.jsonl").is_file() and "set" not in record
    # Candidate 0 keeps its old outcome; candidate 2 is rerun with the new commit; 3..10 fill the task.
    assert len(lb.attempt_dirs(output, T01, 0)) == 1 and len(lb.attempt_dirs(output, T01, 2)) == 4
    plan = next(plan for plan in plans if plan["task"] == T01)
    rows = lb.collect_task(output, plan, suite._defaults([output]))
    assert [row["candidate"] for row in rows] == list(range(11))
    assert rows[0]["evaluator_commit"] == IDENTITY["git_commit"] and rows[0]["success"] is False
    assert rows[1]["status"] == lb.SKIPPED and rows[2]["evaluator_commit"] == NEWER["git_commit"]


def test_first_command_check_accepts_only_the_native_lift_guard():
    np = pytest.importorskip("numpy")
    from handson.evaluation import rollout

    class Env:
        _b320_carton_prelock_lift_clamp_count = {"left": 0, "right": 0}
        _left_tcp_pose = np.array([0.1, 0.2, 0.9975, 1, 0, 0, 0])
        _right_tcp_pose = np.array([0.1, -0.2, 0.9975, 1, 0, 0, 0])

    env = Env()
    before = rollout.lift_guard_snapshot(env)
    env._b320_carton_prelock_lift_clamp_count = {"left": 1, "right": 0}
    guarded = rollout.lift_guarded_sides(env, before)
    assert guarded == {"left": 0.9975}
    requested = np.array([0.1, 0.2, 0.998631835, 1, 0, 0, 0] + [0.0] * 20)

    def received(applied, rotation=0.0, hand=0.0):
        return dict(position_max_abs=max(abs(a - r) for a, r in zip(applied, requested[:3])),
                    rotation_geodesic_rad=rotation, hand_max_abs=hand,
                    high_level_command=list(applied) + [1, 0, 0, 0] + [0.0] * 20)

    held = received([0.1, 0.2, 0.9975])
    assert rollout.first_command_delivered(held, requested, guarded["left"])
    assert not rollout.first_command_delivered(held, requested, None)
    assert not rollout.first_command_delivered(received([0.1001, 0.2, 0.9975]), requested, guarded["left"])
    assert not rollout.first_command_delivered(received([0.1, 0.2, 0.9960]), requested, guarded["left"])
    assert not rollout.first_command_delivered(received([0.1, 0.2, 0.9975], hand=1e-3), requested, 0.9975)
    exact = received(list(requested[:3]))
    assert rollout.first_command_delivered(exact, requested, None)
    assert rollout.lift_guard_snapshot(object()) is None


def _tree(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def test_source_manifest_identifies_an_exported_tree_without_git(tmp_path, monkeypatch):
    root = tmp_path / "export"
    _tree(root, {"handson/a.py": "print(1)\n", "handson/sub/b.json": "{}\n", "README.md": "x\n"})
    files = {name: lb._blob_sha1(root / name) for name in ("handson/a.py", "handson/sub/b.json")}
    (root / lb.SOURCE_MANIFEST).write_text(json.dumps(dict(
        schema="handson_source_manifest_v1", protocol=lb.PROTOCOL, git_commit="a" * 40, scope="handson/",
        files_sha256=lb.sha256_text(lb._canonical(files)), files=files)))
    # Without a git binary, and with git present but outside a checkout of this tree.
    for path in ("", None):
        if path is not None:
            monkeypatch.setenv("PATH", path)
        source = lb.identify_source(root)
        assert source == dict(git_commit="a" * 40, git_dirty=False, check="source_manifest", mismatched=[])
        monkeypatch.undo()
    # Untracked extra files are ignored, as with `git status --untracked-files=no`.
    (root / "handson" / "new.txt").write_text("extra")
    assert lb.identify_source(root)["git_dirty"] is False
    (root / "handson" / "a.py").write_text("print(2)\n")
    (root / "handson" / "sub" / "b.json").unlink()
    source = lb.identify_source(root)
    assert source["git_dirty"] is True and source["mismatched"] == ["handson/a.py", "handson/sub/b.json"]
    data = json.loads((root / lb.SOURCE_MANIFEST).read_text())
    data["files"]["handson/a.py"] = "0" * 40
    (root / lb.SOURCE_MANIFEST).write_text(json.dumps(data))
    with pytest.raises(ValueError):
        lb.identify_source(root)


@pytest.mark.skipif(shutil.which("git") is None, reason="export-source needs git")
def test_export_source_round_trip(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _tree(repo, {"handson/handson/x.py": "X = 1\n", "handson/data.bin": "\u00e9\n", "tools/t.py": "\n"})
    for name in lb.PROTOCOL_FILE_SHA256:
        target = repo / "handson/handson" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(lb.PACKAGE / name, target)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "snapshot"], check=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    assert lb.identify_source(repo)["check"] == "git"
    report = lb.export_source(tmp_path / "out" / "src.tar.gz", "HEAD", root=repo)
    assert report["git_commit"] == commit and report["files"] == 2 + len(lb.PROTOCOL_FILE_SHA256)
    with tarfile.open(tmp_path / "out" / "src.tar.gz") as archive:
        archive.extractall(tmp_path / "unpacked")
    tree = tmp_path / "unpacked" / report["directory"]
    assert (tree / lb.SOURCE_MANIFEST).is_file() and (tree / "tools" / "t.py").is_file()
    monkeypatch.setenv("PATH", "")
    assert lb.identify_source(tree) == dict(git_commit=commit, git_dirty=False, check="source_manifest",
                                            mismatched=[])
    (tree / "handson" / "handson" / "x.py").write_text("X = 2\n")
    assert lb.identify_source(tree)["mismatched"] == ["handson/handson/x.py"]


def test_submission_template_and_plans_use_the_v1_2_protocol():
    template = yaml.safe_load((REPO / "leaderboard/templates/metadata.yaml").read_text())
    assert template["protocol"] == lb.PROTOCOL == "handson-eval-v1.2"
    assert lb.SEED_NAMESPACE == "handson-eval-v1"
    assert set(lb.PROTOCOL_FILES) == {lb.SEED_NAMESPACE, lb.PROTOCOL}
    for track in lb.TRACKS:
        assert {plan["protocol"] for plan in lb.manifest(track)} == {lb.PROTOCOL}


def test_protocol_changes_leave_the_full_public_candidate_stream_intact():
    legacy = "handson-eval-v1"
    old = lb.manifest("multi_task", protocol=legacy)
    assert lb.manifest_sha256(old) == "1eacc3a3f900ecc7badda6a03052c27933506c2f19956cebc2110d0d1526054f"
    assert [dict(plan, protocol=lb.PROTOCOL) for plan in old] == lb.manifest("multi_task")
    assert lb.manifest_sha256(old) != lb.manifest_sha256(lb.manifest("multi_task"))
    assert {k for k, v in lb.PROTOCOL_FILE_SHA256.items() if lb.PROTOCOL_FILES[legacy][k] != v} == {
        "tasks/assets/language_bank.json", "tasks/assets/goals.json"}
    for candidate in lb.candidates("multi_task"):
        key = [legacy, "public", candidate["task"], candidate["candidate"]]
        assert int(lb.sha256_text(lb._canonical(key))[:8], 16) & lb.SEED_MASK == candidate["seed"]


def test_historical_run_is_readable_but_cannot_be_mixed_or_resumed(tmp_path, monkeypatch):
    legacy = "handson-eval-v1"
    old, current = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    current.mkdir()
    plans = lb.manifest("zero_shot", protocol=legacy)
    identity = dict(IDENTITY, protocol=legacy, protocol_files=lb.PROTOCOL_FILES[legacy])
    record = dict(schema=suite.RUN_SCHEMA, protocol=legacy, track="zero_shot", evaluators=[identity],
                  manifest_sha256=lb.manifest_sha256(plans), evaluator_args=[])
    path = old / "SUITE.json"
    path.write_text(json.dumps(record))
    _suite_record(current, "zero_shot")
    _, summary = suite._summarize([old])
    assert summary["protocol"] == legacy and summary["manifest_sha256"] == record["manifest_sha256"]
    with pytest.raises(SystemExit, match="different protocols"):
        suite._summarize([old, current])
    _fake_suite(tmp_path, monkeypatch)
    for args in ([str(old)], [str(tmp_path / "empty"), "--previous", str(old)]):
        with pytest.raises(SystemExit, match="Cannot resume"):
            suite.main(["run", "--track", "zero_shot", "--output", *args, "--dry-run"])
    assert path.read_text() == json.dumps(record) and not (tmp_path / "empty").exists()
    record["evaluators"] = [IDENTITY]
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="released public protocol"):
        suite.run_record(old)


@pytest.mark.parametrize("name,key", [("PROMPT.json", "language_bank_sha256"), ("PROMPT.json", "prompt"),
                                      ("JOB.json", "paper_trial"), ("policy_000/PROTOCOL.json", "prompt")])
def test_current_summaries_reject_stale_or_archived_instruction(tmp_path, name, key):
    task = "t17_open_latched_door"
    plan = next(p for p in lb.manifest("zero_shot") if p["task"] == task)
    attempt = lb.trial_dir(tmp_path, task, 0) / "attempt_00"
    _episode(attempt, task, 0, True, commit=IDENTITY["git_commit"])
    assert lb.collect_row(tmp_path, plan, 0, 0)["status"] == "scored"
    path = attempt / "episode" / name
    path.write_text(json.dumps({**json.loads(path.read_text()), key: "archived"}))
    row = lb.collect_row(tmp_path, plan, 0, 0)
    assert row["status"] == "invalid" and "instruction" in row["reason"]
