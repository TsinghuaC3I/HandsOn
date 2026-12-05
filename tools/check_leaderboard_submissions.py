"""Check every leaderboard submission and the maintainers' annotations.

Used by the leaderboard CI workflow; runs on CPU without Isaac Sim. With
``--changed-from <base>`` it also checks that a pull request touching
leaderboard/submissions changes exactly one submission directory and nothing else.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTE_FIELDS = {"note": str, "date": str, "ranked": bool, "removed": bool}


def annotate(level, path, message):
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level} file={path}::{message}")
    print(f"{level.upper()} {path}: {message}")


def changed_files(base):
    """``(status, path)`` for each file the current branch changes relative to its merge base with ``base``."""
    out = subprocess.run(["git", "-C", str(ROOT), "diff", "--name-status", "--no-renames", "-z", f"{base}...HEAD"],
                         capture_output=True, text=True, check=True).stdout
    fields = out.split("\0")
    return [(fields[i], fields[i + 1]) for i in range(0, len(fields) - 1, 2)]


def main():
    from handson.evaluation import leaderboard as lb
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-ref", default="origin/main",
                        help="Branch that evaluator commits must be on (empty: skip)")
    parser.add_argument("--changed-from", metavar="BASE",
                        help="Pull request base, e.g. origin/main: also check which files the change touches")
    args = parser.parse_args()
    folder = ROOT / lb.SUBMISSIONS_DIR
    failed = False
    if args.changed_from:
        for message in lb.pull_request_scope_errors(changed_files(args.changed_from)):
            annotate("error", lb.SUBMISSIONS_DIR, message)
            failed = True
    submissions, layout = lb.submission_folders(folder)
    for message in layout:
        annotate("error", lb.SUBMISSIONS_DIR, message)
        failed = True
    for path in submissions:
        report = lb.validate_submission(path, git_repo=ROOT, git_ref=args.git_ref or None)
        rel = path.relative_to(ROOT)
        for message in report["errors"]:
            annotate("error", rel, message)
        for message in report["warnings"]:
            annotate("warning", rel, message)
        failed |= bool(report["errors"])
        if not report["errors"]:
            print(f"OK {rel}")
    record = ROOT / "leaderboard" / "annotations.json"
    data = json.loads(record.read_text())
    if data.get("schema") != "handson_leaderboard_annotations_v1" or not isinstance(data.get("entries"), dict):
        annotate("error", record.relative_to(ROOT), "unexpected annotation file schema")
        failed = True
    names = {path.name for path in submissions}
    for name, entry in data.get("entries", {}).items():
        if name not in names:
            annotate("error", record.relative_to(ROOT), f"{name} has no submission directory")
            failed = True
        valid = (isinstance(entry, dict) and isinstance(entry.get("note"), str) and entry["note"].strip()
                 and all(key in NOTE_FIELDS and isinstance(value, NOTE_FIELDS[key]) for key, value in entry.items()))
        if not valid:
            annotate("error", record.relative_to(ROOT),
                     f"{name} needs a non-empty note; optional date, ranked (bool) and removed (bool)")
            failed = True
    print(f"Checked {len(submissions)} submissions")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
