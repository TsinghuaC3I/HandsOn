"""Compare a validated leaderboard submission with unpacked evaluator runs.

CI creates only a sampling plan. A maintainer runs this tool on the raw files.
No downloads, simulator imports or execution of submitted code.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

from handson.evaluation import leaderboard as lb


def plan(submission, *, exhaustive=False):
    """Use the first and last scored candidates of each task, in candidate order."""
    raw = (submission / "results.jsonl").read_bytes()
    by_task = {}
    for line in raw.splitlines():
        row = json.loads(line)
        if row["status"] == "scored":
            by_task.setdefault(row["task"], []).append(row)
    samples = []
    for rows in by_task.values():
        rows.sort(key=lambda r: r["candidate"])
        samples.extend(rows if exhaustive or len(rows) == 1 else [rows[0], rows[-1]])
    summary = read_json(submission / "summary.json")
    return dict(submission=submission.name, results_sha256=hashlib.sha256(raw).hexdigest(),
                protocol=summary["protocol"], track=summary["track"],
                tasks=len(by_task), samples=samples)


def evidence_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name} must be a regular file")
    return path


def read_json(path):
    value = json.loads(evidence_file(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def overrides(data, source):
    """Look for explicit overrides in run, attempt and wrapper metadata."""
    for key, value in data.items():
        if key in ("spp", "totalSpp", "clampSpp", "samples_per_pixel") and value != 32:
            yield f"{source}.{key} differs from 32"
        if key in ("kit_reuse", "reuse_kit") and value is not False:
            yield f"{source}.{key} requires review"
        if isinstance(value, dict):
            yield from overrides(value, f"{source}.{key}")


START = re.compile(r"Loading user config|\[AppLauncher\]: Loading experience|"
                   r"\[carb\] Logging to file|Simulation App Starting|app ready", re.I)
OVERRIDE = re.compile(r"SPEED_SPP|KIT[_ -]REUSE|REUSE[_ -]KIT|/rtx/pathtracing/(?:spp|totalSpp|clampSpp)", re.I)
FRAME = re.compile(r"\bFRAME\s+(?:initial|frame_\d+)\b.*?\bcalls\s+(\d+)\b")


def check_console(path):
    started = False
    reported_calls = set()
    with evidence_file(path).open(errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            started |= bool(START.search(line))
            frame = FRAME.search(line)
            if OVERRIDE.search(line):
                yield f"console.txt:{number} possible renderer or worker override"
            if frame and int(frame[1]) != 18 and frame[1] not in reported_calls:
                reported_calls.add(frame[1])
                yield f"console.txt:{number} {frame[1]} render calls across three views, expected 18"
    if not started:
        yield "console.txt missing worker startup evidence"


def check_attempt(folder, row, commits):
    attempt = read_json(folder / "ATTEMPT.json")
    yield from overrides(attempt, "ATTEMPT.json")
    if row["evaluator_commit"] not in commits:
        yield "evaluator commit missing from SUITE.json"
    # Early suites recorded trial instead of candidate and only stored the commit in SUITE.
    legacy = "candidate" not in attempt and "trial" in attempt
    commit = attempt.get("evaluator_commit", commits[0] if legacy and commits else None)
    if commit != row["evaluator_commit"]:
        yield "ATTEMPT.json evaluator_commit mismatch"
    for field in ("task", "seed", "candidate"):
        key = "trial" if field == "candidate" and field not in attempt else field
        if attempt.get(key) != row[field]:
            yield f"ATTEMPT.json {field} mismatch"
    if attempt.get("exit_code") != 0:
        yield "ATTEMPT.json missing or nonzero exit code"

    yield from check_console(folder / "console.txt")
    episode = folder / "episode"
    if (episode / "ERROR.json").exists():
        yield "scored attempt also contains ERROR.json"
    raw = evidence_file(episode / "RESULT.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["result_sha256"]:
        yield "RESULT.json hash mismatch"
    result = json.loads(raw)
    for key in ("task", "seed", "steps", "success"):
        if not isinstance(result, dict) or result.get(key) != row[key]:
            yield f"RESULT.json {key} mismatch"
    job = read_json(episode / "JOB.json")
    yield from overrides(job, "JOB.json")
    if lb._execution(job) != row["execution"]:
        yield "JOB.json execution settings differ from the submitted row"
    render = read_json(episode / "RENDERING.json")
    if render["room"]["profile"]["spp"] != 32:
        yield "RENDERING.json expected 32 SPP"
    for name in ("camera_initial_000.json", f"camera_frame_{row['steps']:05d}_000.json"):
        camera = read_json(episode / name)
        passes = camera.get("renders_per_view")
        if isinstance(passes, dict):
            valid = len(passes) == 3 and all(n == 6 for n in passes.values())
        else:
            valid = passes == 6
        if not valid or camera.get("render_calls", 18) != 18:
            yield f"{name} expected six renders per view"


def audit(review, runs):
    findings = []
    revisions = {}
    for root in runs:
        try:
            suite = read_json(root / "SUITE.json")
            findings.extend(overrides(suite, str(root / "SUITE.json")))
            if any(suite.get(k) != review[k] for k in ("track", "protocol")):
                findings.append(f"{root}/SUITE.json: track or protocol mismatch")
            identities = suite.get("evaluators") or [suite.get("evaluator")]
            revisions[root] = [e["git_commit"] for e in identities if isinstance(e, dict)
                               and e.get("git_dirty") is False]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            findings.append(f"{root}/SUITE.json: {exc}")

    checked = 0
    for row in review["samples"]:
        relative = Path(row["task"]) / f"{row['candidate']:03d}" / row["scored_attempt"]
        folders = [root / prefix / relative for root in runs for prefix in ("trials", "runs")
                   if (root / prefix / relative).is_dir()]
        if len(folders) != 1:
            findings.append(f"{relative}: expected one scored attempt, found {len(folders)}")
            continue
        try:
            root = lb.run_root(folders[0])
            episode = folders[0] / "episode"
            if episode.resolve() != root.resolve() / episode.relative_to(root):
                raise ValueError("symlink in attempt path")
            checks = check_attempt(folders[0], row, revisions.get(root, []))
            findings.extend(f"{relative}: {message}" for message in checks)
            checked += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            findings.append(f"{relative}: incomplete or malformed evidence ({exc})")
    return dict(submission=review["submission"], results_sha256=review["results_sha256"],
                selected=len(review["samples"]), inspected=checked, findings=findings,
                manual_review_required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--all", action="store_true", help="Inspect every scored attempt")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="Only print the sample plan")
    mode.add_argument("--runs", type=Path, nargs="+", help="Unpacked directories containing SUITE.json")
    args = parser.parse_args()
    errors = lb.validate_submission(args.submission)["errors"]
    if errors:
        parser.error("\n".join(errors))
    review = plan(args.submission, exhaustive=args.all)
    if args.plan:
        print(json.dumps(review, indent=2))
        return 0
    report = audit(review, args.runs)
    print(json.dumps(report, indent=2))
    return int(bool(report["findings"]))


if __name__ == "__main__":
    raise SystemExit(main())
