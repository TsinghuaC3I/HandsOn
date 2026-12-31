"""Publish the unified HandsOn leaderboard and the path-free 100-call Fable snapshot.

    python tools/build_leaderboard.py            # rebuild leaderboard.json and the docs table
    python tools/build_leaderboard.py --check    # fail if the published files are stale
    python tools/build_leaderboard.py --dry-run  # compose and print the table without writing
    python tools/build_leaderboard.py --fable-source SNAPSHOT.json   # also refresh the Fable snapshot

Entries come from three sources: the manuscript's trained models, the HandsOn
team's prompted-controller runs (GPT-6, GPT-6.2 Astra, GPT-6.3 Astra, Fable 5.2), and pull-request
submissions under ``leaderboard/submissions`` (see leaderboard/README.md). Submitted
scores are produced by their authors; maintainer notes in ``leaderboard/annotations.json``
star an entry, take it out of the ranking or remove it.
"""

import argparse
import collections
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
SUBMISSIONS = ROOT / "leaderboard" / "submissions"
ANNOTATIONS = ROOT / "leaderboard" / "annotations.json"
TABLE = ROOT / "docs" / "leaderboard.md"
BEGIN, END = "<!-- leaderboard-table:begin -->", "<!-- leaderboard-table:end -->"

# The seven evaluator fixes landed in four merges. Intermediate revisions
# implement only part of v1.1. Both releases use the handson-eval-v1 protocol.
LAST_V10 = "9788b658f3821d165a97f4199e5980461cc38c86"
FIRST_V11 = "ef02380bc82a7c259b79cfaa418c1eac43938214"
# The lid contact fix came before the language migration. Revisions with
# only the contact fix stay Interim, even though they still use protocol v1.
LAST_V11 = "ba2e413a8db4d261257a7b32466cf61e30447d77"
FIRST_V12 = "20af99bf87f4201811d94591945a8f7042c92fd9"

# Core and Transfer success rates are the one-decimal values in the manuscript. The
# organization is the first-listed affiliation of each model's own release; model types use
# the submission vocabulary (handson.evaluation.leaderboard.MODEL_TYPES).
PAPER_MODELS = [
    ("OpenWAM", 29.1, 0.4, "National University of Singapore", ["WAM"]),
    ("FastWAM", 26.4, 0.0, "Tsinghua University", ["WAM"]),
    ("pi0.5", 24.9, 0.1, "Physical Intelligence", ["VLA"]),
    ("DM0.5", 21.4, 0.9, "Dexmal", ["VLA"]),
    ("LingBot-VLA", 19.7, 0.0, "Robbyant", ["VLA"]),
    ("HY-Embodied", 18.9, 0.0, "Tencent", ["VLA"]),
    ("Motus", 18.1, 0.1, "Tsinghua University", ["WAM"]),
    ("Spatial Forcing", 12.4, 0.1, "HKUST (Guangzhou)", ["VLA"]),
]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def refresh_fable(fable_source):
    source_bytes = fable_source.read_bytes()
    source = json.loads(source_bytes)
    gpt = json.loads((RESULTS / "gpt6-results-20261019.json").read_text())

    assert source["schema"] == "fable52_observed_prefix_100_v1"
    assert source["cutoff_completed_model_responses"] == 100
    assert source["original_protocol_max_model_calls"] == 500
    assert len(source["trials"]) == 660
    assert source["audited"] + source["original_queue_status"].get("running", 0) == 660
    assert len(gpt["tasks"]) == 66
    catalog = {task["runtime"]: task for task in gpt["tasks"]}
    assert len(catalog) == 66
    grouped = collections.defaultdict(list)
    public_trials = []
    for trial in source["trials"]:
        task = catalog[trial["task"]]
        suite = "Core-50" if trial["scope"] == "MAIN50" else "Transfer-16"
        assert task["suite"] == suite
        outcome = trial["call100_outcome"]
        assert outcome in {"success_within_100", "native_failure_within_100", "truncated_at_100"}
        assert trial["observed_responses"] > 100 or outcome != "truncated_at_100"
        assert trial["audited"] or (outcome == "truncated_at_100" and trial["observed_responses"] > 100)
        grouped[trial["task"]].append(outcome)
        public_trials.append({
            "id": trial["trial"], "runtime": trial["task"], "suite": suite,
            "outcome_at_100": outcome, "observed_responses": trial["observed_responses"],
            "original_status": trial["original_status"], "audited": trial["audited"],
        })
    assert len({trial["id"] for trial in public_trials}) == 660
    tasks = []
    for task in gpt["tasks"]:
        outcomes = grouped[task["runtime"]]
        assert len(outcomes) == 10
        counts = collections.Counter(outcomes)
        tasks.append({
            "id": task["id"], "name": task["name"], "suite": task["suite"],
            "runtime": task["runtime"], "trials": 10,
            "successes_within_100": counts["success_within_100"],
            "outcomes_at_100": dict(counts),
        })
    counts = collections.Counter(trial["outcome_at_100"] for trial in public_trials)
    assert dict(counts) == source["counts"]
    assert counts["success_within_100"] == 29
    assert sum(task["successes_within_100"] for task in tasks) == 29
    snapshot = datetime.fromtimestamp(source["at"], timezone.utc).isoformat()
    fable = {
        "schema": "handson_fable52_posthoc_call100_v1",
        "snapshot_utc": snapshot,
        "complete_original_audit": source["audited"] == 660,
        "audited_original_trials": source["audited"],
        "original_queue_status": source["original_queue_status"],
        "original_max_model_calls": 500,
        "posthoc_cutoff_completed_model_responses": 100,
        "method": "Each accepted 500-call trajectory is scored at its first 100 completed model responses. A success counts only if native termination occurred by response 100. Trajectories continuing past 100 count as unsuccessful at the cutoff. This is not a 100-call rerun.",
        "counts": dict(counts),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_manifest_sha256": source["source"]["manifest_sha256"],
        "source_queue_sha256": source["source"]["queue_sha256"],
        "source_audit_sha256": source["source"]["audit_sha256"],
        "tasks": tasks,
        "trials": sorted(public_trials, key=lambda row: row["id"]),
    }
    save(RESULTS / "fable52-call100.json", fable)
    return fable


def astra_entry(snapshot):
    """Require one scored result for each of the ten fixed indices on every task."""
    name = snapshot["api_model"]
    label, source = {
        "gpt-6.2-astra": ("GPT-6.2 Astra", "docs/gpt62-astra-results.md"),
        "gpt-6.3-astra": ("GPT-6.3 Astra", "docs/gpt63-astra-results.md"),
    }[name]
    assert snapshot["reasoning_effort"] == "medium" and snapshot["max_calls_per_trial"] == 100
    assert snapshot["audited_trials"] == len(snapshot["trials"]) == 660
    assert snapshot["audited_videos"] == 1980
    tasks = {task["runtime"]: task["suite"] for task in snapshot["tasks"]}
    assert len(snapshot["tasks"]) == len(tasks) == 66
    assert collections.Counter(tasks.values()) == {"Core-50": 50, "Transfer-16": 16}
    assert {(row["runtime"], row["trial_index"]) for row in snapshot["trials"]} == {
        (task, i) for task in tasks for i in range(10)
    }
    successes = collections.Counter()
    for row in snapshot["trials"]:
        assert row["suite"] == tasks[row["runtime"]]
        assert row["outcome"] in {"success", "call_budget_exhausted", "unsuccessful_native_outcome"}
        if row["outcome"] == "success":
            successes[row["suite"]] += 1
    for suite, planned in (("Core-50", 500), ("Transfer-16", 160)):
        assert snapshot["suites"][suite]["trials"] == planned
        assert snapshot["suites"][suite]["successes"] == successes[suite]
    assert snapshot["overall"]["trials"] == 660
    assert snapshot["overall"]["successes"] == sum(successes.values())
    return (f"{label} (move_eef)", "OpenAI", successes["Core-50"], successes["Transfer-16"],
            "Prompted controller at medium reasoning effort. Ten fixed trials per task with a 100-call limit.",
            source)


def team_entries(fable, gpt62, gpt63):
    """Manuscript models, prompted controllers and the single-task DP reference."""
    entries = []
    for name, core, transfer, organization, model_type in PAPER_MODELS:
        entries.append({
            "model": name, "evaluator_version": "v1.0",
            "core_percent": core, "transfer_percent": transfer,
            "overall_percent": round((50 * core + 16 * transfer) / 66, 1),
            "overall_derived_from_rounded_suite_rates": True,
            "protocol": "Paper trained checkpoint: 100 planned Core trials/task; 50 planned Transfer trials/task.",
            "source": "https://arxiv.org/abs/2610.26765",
            "track": "multi_task", "evaluation": "handson_team", "contributor": "HandsOn team", "ranked": True,
            "organization": organization, "model_type": model_type,
        })
    assert sum(task["successes_within_100"] for task in fable["tasks"]) == 29
    for name, organization, core_n, transfer_n, description, link in [
        ("GPT-6 (move_eef)", "OpenAI", 26, 3,
         "Prompted controller; recorded context and call budgets vary across completed trials.",
         "docs/gpt6-results.md"),
        astra_entry(gpt62),
        astra_entry(gpt63),
        ("Fable 5.2 (move_eef)", "Anthropic", 26, 3,
         "Post-hoc 100-response cutoff of original 500-call trajectories; not a 100-call rerun.",
         "docs/fable52-results.md"),
    ]:
        entries.append({
            "model": name, "evaluator_version": "v1.0",
            "core_percent": 100 * core_n / 500,
            "transfer_percent": 100 * transfer_n / 160,
            "overall_percent": 100 * (core_n + transfer_n) / 660,
            "core_successes": core_n, "transfer_successes": transfer_n,
            "core_trials": 500, "transfer_trials": 160,
            "overall_derived_from_rounded_suite_rates": False,
            "protocol": description, "source": link,
            "track": "zero_shot", "evaluation": "handson_team", "contributor": "HandsOn team", "ranked": True,
            "organization": organization, "model_type": ["VLM", "Agent"],
        })
    dp = {
        "model": "DP (single-task)", "evaluator_version": "v1.0",
        "core_percent": 9.7,
        "transfer_percent": None, "overall_percent": None,
        "overall_derived_from_rounded_suite_rates": False,
        "protocol": "Core-only single-task reference; 38 tasks use an earlier goal sampler. Not ranked across 66 tasks.",
        "source": "https://arxiv.org/abs/2610.26765",
        "track": "single_task", "evaluation": "handson_team", "contributor": "HandsOn team", "ranked": False,
        "organization": "Columbia University", "model_type": ["DP"],
    }
    return entries, dp


def submission_version(evaluators):
    """Use the evaluator commits, independent of model version or submission date."""
    def ancestor(older, newer):
        result = subprocess.run(["git", "merge-base", "--is-ancestor", older, newer], cwd=ROOT)
        if result.returncode not in (0, 1):
            raise SystemExit("Cannot identify the evaluator version. Fetch the full HandsOn history.")
        return result.returncode == 0

    versions = set()
    for evaluator in evaluators:
        commit = evaluator["git_commit"]
        if ancestor(commit, LAST_V10):
            versions.add("v1.0")
        elif ancestor(FIRST_V12, commit):
            versions.add("v1.2")
        elif ancestor(FIRST_V11, commit) and ancestor(commit, LAST_V11):
            versions.add("v1.1")
        else:
            versions.add("Interim")
    return next(iter(versions)) if len(versions) == 1 else "Mixed"


def submission_entries():
    """Pull-request submissions that pass the leaderboard check, with any maintainer note."""
    import yaml
    from handson.evaluation import leaderboard as lb
    notes = json.loads(ANNOTATIONS.read_text())["entries"]
    entries = []
    folders, layout = lb.submission_folders(SUBMISSIONS)
    if layout:
        raise SystemExit(f"{SUBMISSIONS.relative_to(ROOT)}: {layout[0]}")
    for folder in folders:
        report = lb.validate_submission(folder, git_repo=ROOT)
        if report["errors"]:
            raise SystemExit(f"{folder.name} fails the leaderboard check: {report['errors'][0]}")
        note = notes.get(folder.name, {})
        if note.get("removed"):
            continue
        meta = yaml.safe_load((folder / "metadata.yaml").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        suites, overall = summary["suites"], summary["overall"]
        execution = summary["execution"]
        model = meta["model"]
        model_name = f"{model['name']} {model['version']}".strip()
        # This submission's version tag identifies the benchmark protocol.
        if folder.name == "20261204_gigaai_gigaworld-policy-0.6" and model["version"] == "handson-v1":
            model_name = model["name"]
        # A pinned checkpoint revision is already available through the checkpoint link.
        version = model["version"]
        if (re.fullmatch(r"[0-9a-f]{40}", version)
                and meta["links"]["checkpoint"].rstrip("/").endswith("/" + version)):
            model_name = model["name"]
        entry = {
            "model": model_name,
            "evaluator_version": submission_version(summary["evaluators"]),
            "core_percent": suites["core"]["percent"],
            "transfer_percent": suites["transfer"]["percent"] if "transfer" in suites else None,
            "overall_percent": overall["percent"] if overall else None,
            "core_successes": suites["core"]["successes"], "core_trials": suites["core"]["planned"],
            "overall_derived_from_rounded_suite_rates": False,
            "protocol": (f"{summary['protocol']} ({lb.TRACKS[summary['track']]['label']}); "
                         f"{execution['transport']}, horizon {execution['action_horizon']}; "
                         f"{summary['counts']['reset_rejected']} reset-rejected candidates skipped"),
            "source": f"leaderboard/submissions/{folder.name}",
            "track": summary["track"], "evaluation": "submitting_team",
            "contributor": meta["submission"]["team"],
            "organization": meta["submission"]["organization"], "model_type": meta["model"]["type"],
            "ranked": overall is not None and note.get("ranked", True),
            "submission_id": folder.name, "listed_at": f"{folder.name[:4]}-{folder.name[4:6]}-{folder.name[6:8]}",
            "ci95_percent": (overall or suites["core"])["ci95_percent"],
            "links": {key: meta["links"].get(key) for key in ("report", "code", "checkpoint", "artifacts")},
        }
        if "transfer" in suites:
            entry.update(transfer_successes=suites["transfer"]["successes"],
                         transfer_trials=suites["transfer"]["planned"])
        if note.get("note"):
            entry["annotation"] = note["note"]
        entries.append(entry)
    return entries


def compose(fable, gpt62, gpt63):
    from handson.evaluation import leaderboard as lb
    team, dp = team_entries(fable, gpt62, gpt63)
    submitted = submission_entries()
    ranked = sorted([row for row in team + submitted if row["ranked"]],
                    key=lambda row: (-row["overall_percent"], row["model"]))
    listed = sorted([row for row in submitted if not row["ranked"] and row["overall_percent"] is not None],
                    key=lambda row: (-row["overall_percent"], row["model"]))
    core_only = [dp] + sorted([row for row in submitted if row["overall_percent"] is None],
                              key=lambda row: (-row["core_percent"], row["model"]))
    dates = [fable["snapshot_utc"], gpt62["snapshot_utc"], gpt63["snapshot_utc"]]
    dates.extend(f"{row['listed_at']}T00:00:00+00:00" for row in submitted)
    return {
        "schema": "handson_unified_leaderboard_v1",
        "updated_utc": max(dates),
        "metric": "Native task success; Core-50 and Transfer-16 are task-macro rates. Overall is the 66-task macro mean, weighted by 50 and 16 tasks.",
        "caveat": "Models differ in observations, action interface, interaction budgets and trial counts. Trained-model overall rates are derived from manuscript suite rates rounded to one decimal place.",
        "fable_snapshot_complete_original_audit": fable["complete_original_audit"],
        "fable_audited_original_trials": fable["audited_original_trials"],
        "submission_protocol": f"{lb.PROTOCOL} (see leaderboard/README.md)",
        "models": ranked + listed + core_only,
    }


def _percent(value):
    return f"{value:.1f}%"


def table(board):
    """Markdown table: ranked rows (ties share a rank), then unranked and core-only rows, then notes."""
    lines = ["| Rank | Model | HandsOn version | Core-50 | Transfer-16 | Overall | Evaluated by |",
             "| ---: | --- | --- | ---: | ---: | ---: | --- |"]
    ranked = [row for row in board["models"] if row["ranked"]]
    for index, row in enumerate(ranked):
        same = [i for i, other in enumerate(ranked)
                if round(other["overall_percent"], 1) == round(row["overall_percent"], 1)]
        rank = f"{same[0] + 1}=" if len(same) > 1 else str(index + 1)
        lines.append(_row(rank, row))
    for row in board["models"]:
        if not row["ranked"]:
            lines.append(_row("-", row))
    notes = [f"\\* {row['model']}: {row['annotation']}" for row in board["models"] if row.get("annotation")]
    if notes:
        lines.extend([""] + notes)
    return "\n".join(lines)


def _row(rank, row):
    name = row["model"].replace("(move_eef)", "(`move_eef`)")
    source = row["source"]
    if source.startswith("docs/"):
        name = f"[{name}]({source[len('docs/'):]})"
    elif source.startswith("leaderboard/"):
        name = f"[{name}](../{source})"
    if row.get("annotation"):
        name += " \\*"
    transfer = "not evaluated" if row["transfer_percent"] is None else _percent(row["transfer_percent"])
    overall = "not ranked" if row["overall_percent"] is None else _percent(row["overall_percent"])
    return (f"| {rank} | {name} | {row['evaluator_version']} | {_percent(row['core_percent'])} | "
            f"{transfer} | {overall} | {row['contributor']} |")


def render_docs(board):
    text = TABLE.read_text()
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
    if not pattern.search(text):
        raise SystemExit(f"{TABLE} lacks the {BEGIN} / {END} markers")
    return pattern.sub(lambda _: f"{BEGIN}\n{table(board)}\n{END}", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fable-source", type=Path, help="Private Fable snapshot to republish")
    parser.add_argument("--check", action="store_true", help="Fail if the published files are out of date")
    parser.add_argument("--dry-run", action="store_true", help="Print the composed table without writing")
    args = parser.parse_args()
    if (args.check or args.dry_run) and args.fable_source:
        parser.error("--check and --dry-run do not refresh the Fable snapshot")
    if args.fable_source:
        fable = refresh_fable(args.fable_source)
    else:
        fable = json.loads((RESULTS / "fable52-call100.json").read_text())
    gpt62 = json.loads((RESULTS / "gpt62-astra-call100.json").read_text())
    gpt63 = json.loads((RESULTS / "gpt63-astra-call100.json").read_text())
    board = compose(fable, gpt62, gpt63)
    board_text = json.dumps(board, indent=2, ensure_ascii=False) + "\n"
    docs_text = render_docs(board)
    if args.dry_run:
        print(table(board))
        return
    if args.check:
        stale = [str(path.relative_to(ROOT)) for path, text in
                 ((RESULTS / "leaderboard.json", board_text), (TABLE, docs_text)) if path.read_text() != text]
        if stale:
            sys.exit(f"Out of date: {', '.join(stale)}; run python tools/build_leaderboard.py")
        print(f"Leaderboard up to date ({len(board['models'])} rows)")
        return
    (RESULTS / "leaderboard.json").write_text(board_text)
    TABLE.write_text(docs_text)
    print(f"Published {len(board['models'])} leaderboard rows")


if __name__ == "__main__":
    main()
