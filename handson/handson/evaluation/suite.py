"""Run, summarize and check the HandsOn leaderboard protocol (handson-eval-v1.2).

    python -m handson.evaluation.suite run --track multi_task --output runs/my-model \\
        --gpus 0,1,2,3 -- --host 127.0.0.1 --port 8000 --policy-metadata expected.json
    python -m handson.evaluation.suite summarize runs/my-model --out leaderboard/submissions/<id>
    python -m handson.evaluation.suite check leaderboard/submissions/<id>

Every candidate runs ``python -m handson.evaluation`` once per attempt, in a fresh
Isaac Sim worker, with the candidate's public seed. Each task evaluates its
candidates in order. A candidate whose native reset is rejected before the
policy acts is skipped and the next candidate takes its trial slot, until the
task has its planned trials. Arguments after ``--`` go to the evaluator
unchanged (policy transport, metadata and execution settings).
"""
import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import leaderboard as lb

RESERVED = ("--task", "--config", "--seed", "--output", "--paper-trial", "--inspect-paper-trial",
            "--paper-variant", "--diagnostic-steps", "--max-policy-steps", "--worker", "--physics-backend",
            "--list", "--check")
RUN_SCHEMA = "handson_suite_run_v2"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write(path, data):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _passthrough(args):
    for value in args:
        flag = value.split("=", 1)[0]
        if flag in RESERVED:
            raise SystemExit(f"{flag} is set by the suite and cannot be passed to the evaluator")
    return list(args)


def _select(plans, args):
    """Tasks of this invocation; ``--shard i/n`` splits whole tasks across machines."""
    tasks = set(args.tasks.split(",")) if args.tasks else None
    if tasks:
        unknown = tasks - {plan["task"] for plan in plans}
        if unknown:
            raise SystemExit(f"Tasks not in this track: {sorted(unknown)}")
    index, count = (int(x) for x in args.shard.split("/")) if args.shard else (0, 1)
    if not 0 <= index < count:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    return [plan for i, plan in enumerate(plans)
            if i % count == index and (tasks is None or plan["task"] in tasks)]


def run_record(folder, *, for_resume=False):
    """SUITE.json of a run directory, with the evaluator list of older (single-evaluator) runs."""
    path = Path(folder) / "SUITE.json"
    if not path.is_file():
        raise SystemExit(f"{folder} is not a suite run directory")
    record = json.loads(path.read_text())
    evaluators = record.get("evaluators") or [record.get("evaluator")]
    protocol = record.get("protocol")
    if (not isinstance(protocol, str) or protocol not in lb.PROTOCOL_FILES
            or record.get("set", "public") != "public" or not all(
                isinstance(e, dict) and e.get("protocol") == protocol
                and e.get("protocol_files") == lb.PROTOCOL_FILES[protocol] for e in evaluators)):
        raise SystemExit(f"{folder} does not match a released public protocol")
    if for_resume and protocol != lb.PROTOCOL:
        raise SystemExit(f"Cannot resume {protocol} with {lb.PROTOCOL}. Start a new run directory.")
    if record.get("schema") == RUN_SCHEMA:
        plans = lb.manifest(record["track"], protocol=protocol)
        if record.get("manifest_sha256") != lb.manifest_sha256(plans):
            raise SystemExit(f"{folder} has a different plan for {protocol}")
    return dict(record, evaluators=evaluators)


def _prepare_run(output, plans, args, passthrough):
    """Create or resume ``output``. Resuming with a newer evaluator commit keeps earlier attempts."""
    output.mkdir(parents=True, exist_ok=True)
    source = lb.identify_source()
    identity = lb.evaluator_identity(source)
    if identity["git_commit"] is None:
        raise SystemExit("Cannot identify the evaluator commit. Run the suite from a git checkout of HandsOn "
                         "with git on PATH, or, on a machine without git, from a tree unpacked from "
                         "`python -m handson.evaluation.suite export-source` (it carries HANDSON_SOURCE.json)")
    if identity["git_dirty"] and not args.allow_dirty:
        detail = ""
        if source["check"] == "source_manifest":
            shown = ", ".join(source["mismatched"][:5])
            detail = f" ({len(source['mismatched'])} files differ from HANDSON_SOURCE.json, e.g. {shown})"
        raise SystemExit(f"The evaluator has local changes under handson/{detail}; use an unmodified tree "
                         "(--allow-dirty records a run that cannot be submitted)")
    if identity["protocol_files"] != lb.PROTOCOL_FILE_SHA256:
        raise SystemExit(f"Protocol files differ from {lb.PROTOCOL}; use an unmodified release")
    record = dict(schema=RUN_SCHEMA, protocol=lb.PROTOCOL, track=args.track,
                  manifest_sha256=lb.manifest_sha256(plans), evaluator_args=passthrough)
    path = output / "SUITE.json"
    if path.exists():
        previous = run_record(output, for_resume=True)
        if previous.get("track") != args.track or previous.get("evaluator_args") != passthrough:
            raise SystemExit(f"{output} holds a run with a different track or evaluator arguments; "
                             "use a new output directory")
        stored = json.loads(path.read_text())
        evaluators = list(previous["evaluators"])
        if identity["git_commit"] not in [e["git_commit"] for e in evaluators]:
            evaluators.append(identity)
            print(f"Resuming {output} with evaluator {identity['git_commit'][:12]}: completed and reset-rejected "
                  "candidates are kept; unfinished candidates get a new retry budget", flush=True)
        if stored.get("schema") != RUN_SCHEMA or stored.get("evaluators") != evaluators:
            if stored.get("schema") != RUN_SCHEMA and (output / "MANIFEST.jsonl").is_file():
                # Runs started before candidate skipping listed one row per fixed trial.
                os.replace(output / "MANIFEST.jsonl", output / "MANIFEST.trials-v1.jsonl")
            data = {k: v for k, v in stored.items() if k not in ("evaluator", "set")}
            data.update(record, evaluators=evaluators, updated_utc=_now())
            _write(path, data)
    else:
        evaluators = [identity]
        _write(path, dict(record, evaluators=evaluators, created_utc=_now(), source_check=source["check"]))
    manifest = output / "MANIFEST.jsonl"
    if not manifest.exists():
        manifest.write_text("".join(lb._canonical(plan) + "\n" for plan in plans))
    return identity, evaluators


def _defaults(runs):
    """Run path -> commit for attempts that predate the recorded ``evaluator_commit``."""
    return {str(Path(folder)): run_record(folder)["evaluators"][0]["git_commit"] for folder in runs}


class Runner:
    def __init__(self, output, previous, passthrough, args, commit):
        self.output, self.passthrough, self.args, self.commit = output, passthrough, args, commit
        self.runs = [output, *previous]
        self.defaults = _defaults(self.runs)
        self.lock = threading.Lock()
        self.running = {}
        self.stopping = False
        self.next = {}
        self.done = self.failed = self.successes = self.rejected = 0

    def budget_left(self, task, candidate):
        """Attempts with the current evaluator commit; interrupted attempts do not count."""
        used = 0
        for attempt in lb.attempt_dirs(self.runs, task, candidate):
            record = attempt / "ATTEMPT.json"
            if not record.is_file():
                continue
            data = json.loads(record.read_text())
            commit = data.get("evaluator_commit") or self.defaults.get(str(lb.run_root(attempt)))
            used += data.get("exit_code") != "interrupted" and commit == self.commit
        return used < self.args.max_attempts

    def initial(self, plan):
        trials, _, self.next[plan["task"]] = lb.assign(self.runs, plan)
        return [(plan, candidate) for candidate in trials
                if lb.candidate_state(self.runs, plan["task"], candidate)[0] == "open"
                and self.budget_left(plan["task"], candidate)]

    def replacement(self, plan):
        """Next candidate for a trial slot freed by a reset rejection (caller holds the lock)."""
        task = plan["task"]
        while self.next[task] < plan["max_candidates"]:
            candidate = self.next[task]
            self.next[task] += 1
            state, _ = lb.candidate_state(self.runs, task, candidate)
            if state == "accepted":
                return "filled", None
            if state == "open":
                return ("run", candidate) if self.budget_left(task, candidate) else ("unfilled", None)
        return "unfilled", None

    def command(self, plan, candidate, attempt):
        seed = lb.public_seed(plan["task"], candidate)
        return [sys.executable, "-m", "handson.evaluation", "--task", plan["task"], "--seed", str(seed),
                "--output", str(attempt / "episode"), *self.passthrough]

    def run_one(self, plan, candidate, gpu):
        folder = lb.trial_dir(self.output, plan["task"], candidate)
        folder.mkdir(parents=True, exist_ok=True)
        attempt = folder / f"attempt_{len(lb.attempt_dirs(self.runs, plan['task'], candidate)):02d}"
        attempt.mkdir()
        env = dict(os.environ)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        started = time.monotonic()
        with open(attempt / "console.txt", "w") as log:
            proc = subprocess.Popen(self.command(plan, candidate, attempt), stdout=log, stderr=subprocess.STDOUT,
                                    env=env, start_new_session=True)
            with self.lock:
                self.running[proc.pid] = proc
            try:
                code = proc.wait(timeout=self.args.timeout or None)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                code = "timeout"
            finally:
                with self.lock:
                    self.running.pop(proc.pid, None)
        if self.stopping:
            code = "interrupted"
        cache = attempt / "episode" / "scene-cache"
        if not self.args.keep_scene_cache and lb.attempt_complete(attempt) and cache.is_dir():
            shutil.rmtree(cache, ignore_errors=True)  # per-episode asset conversion workspace
        _write(attempt / "ATTEMPT.json", dict(task=plan["task"], candidate=candidate,
               seed=lb.public_seed(plan["task"], candidate), evaluator_commit=self.commit, gpu=gpu,
               exit_code=code, wall_seconds=round(time.monotonic() - started, 1), finished_utc=_now()))
        return lb.attempt_state(attempt), attempt

    def worker(self, jobs, gpu, total):
        while not self.stopping:
            try:
                plan, candidate = jobs.get_nowait()
            except queue.Empty:
                return
            task = plan["task"]
            state, attempt = self.run_one(plan, candidate, gpu)
            outcome, follow = "error", None
            if state == "complete":
                success = json.loads((attempt / "episode" / "RESULT.json").read_text()).get("success")
                outcome = "success" if success else "failure"
            elif state == lb.SKIPPED:
                outcome = "reset rejected"
            retry = state == "error" and not self.stopping and self.budget_left(task, candidate)
            with self.lock:
                if state == "complete":
                    self.done += 1
                    self.successes += outcome == "success"
                elif state == lb.SKIPPED and not self.stopping:
                    self.rejected += 1
                    follow = self.replacement(plan)
                    if follow[0] == "filled":
                        self.done += 1
                    elif follow[0] == "unfilled":
                        self.failed += 1
                elif not retry and not self.stopping:
                    self.failed += 1
                note = " retrying" if retry else ""
                if follow and follow[0] == "run":
                    note = f" -> candidate {follow[1]:03d}"
                elif follow and follow[0] == "unfilled":
                    note = " -> no candidate left"
                print(f"[{self.done + self.failed}/{total}] {task} candidate {candidate:03d} "
                      f"seed {lb.public_seed(task, candidate)} -> {outcome} ({attempt.name}, gpu {gpu}){note}",
                      flush=True)
            if retry:
                jobs.put((plan, candidate))
            if follow and follow[0] == "run":
                jobs.put((plan, follow[1]))

    def stop(self):
        self.stopping = True
        with self.lock:
            for proc in list(self.running.values()):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def cmd_run(args, passthrough):
    output = Path(args.output)
    plans = lb.manifest(args.track)
    selected = _select(plans, args)
    previous = [Path(folder) for folder in args.previous or []]
    for folder in previous:
        if run_record(folder, for_resume=True)["track"] != args.track:
            raise SystemExit(f"{folder} is a run of another track")
    identity, _ = _prepare_run(output, plans, args, passthrough)
    runner = Runner(output, previous, passthrough, args, identity["git_commit"])
    try:
        todo = [job for plan in selected for job in runner.initial(plan)]
    except ValueError as exc:
        raise SystemExit(str(exc))
    planned = sum(plan["trials"] for plan in selected)
    print(f"{lb.PROTOCOL} {args.track}: {len(selected)} tasks, {planned} planned trials, "
          f"{len(todo)} candidates to run", flush=True)
    if args.dry_run:
        for plan, candidate in todo:
            folder = lb.trial_dir(output, plan["task"], candidate)
            attempt = folder / f"attempt_{len(lb.attempt_dirs(runner.runs, plan['task'], candidate)):02d}"
            print(" ".join(runner.command(plan, candidate, attempt)))
        return
    gpus = args.gpus.split(",") if args.gpus else [None]
    slots = [gpu for gpu in gpus for _ in range(args.per_gpu)]
    jobs = queue.Queue()
    for job in todo:
        jobs.put(job)
    threads = [threading.Thread(target=runner.worker, args=(jobs, gpu, len(todo)), daemon=True) for gpu in slots]
    for thread in threads:
        thread.start()
    try:
        while any(thread.is_alive() for thread in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping: killing running episodes; rerun the same command to resume", flush=True)
        runner.stop()
        raise SystemExit(130)
    print(f"Completed {runner.done}/{len(todo)} trials ({runner.successes} successes); "
          f"skipped {runner.rejected} reset-rejected candidates; {runner.failed} trials unfilled "
          f"after {args.max_attempts} attempts or the candidate budget", flush=True)
    if runner.failed:
        raise SystemExit(1)


def _summarize(dirs):
    records = [run_record(folder) for folder in dirs]
    tracks = {record["track"] for record in records}
    if len(tracks) != 1:
        raise SystemExit("Run directories belong to different tracks")
    track = tracks.pop()
    protocols = {record["protocol"] for record in records}
    if len(protocols) != 1:
        raise SystemExit("Run directories belong to different protocols")
    protocol = protocols.pop()
    evaluators = []
    for record in records:
        for evaluator in record["evaluators"]:
            if evaluator["git_commit"] not in [e["git_commit"] for e in evaluators]:
                evaluators.append(evaluator)
    plans = lb.manifest(track, protocol=protocol)
    defaults = _defaults(dirs)
    try:
        results = [row for plan in plans for row in lb.collect_task(list(dirs), plan, defaults)]
    except ValueError as exc:
        raise SystemExit(str(exc))
    summary = lb.build_summary(results, track, evaluators, lb.manifest_sha256(plans), protocol=protocol)
    return results, summary


def _print_summary(summary):
    counts = summary["counts"]
    print(f"{summary['protocol']} {summary['track']}: {counts['scored']}/{counts['planned']} scored, "
          f"{counts['invalid']} invalid, {counts['missing']} missing; "
          f"{counts['reset_rejected']} reset-rejected candidates skipped")
    for suite, block in summary["suites"].items():
        print(f"  {lb.SUITE_LABELS[suite]}: {block['percent']:.2f}% (95% CI {block['ci95_percent'][0]:.2f}–"
              f"{block['ci95_percent'][1]:.2f}), {block['successes']}/{block['planned']}")
    if summary["overall"]:
        block = summary["overall"]
        print(f"  Overall (66-task macro): {block['percent']:.2f}% (95% CI {block['ci95_percent'][0]:.2f}–"
              f"{block['ci95_percent'][1]:.2f})")


def cmd_summarize(args):
    results, summary = _summarize(args.runs)
    out = Path(args.out or args.runs[0])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text(lb.results_text(results))
    _write(out / "summary.json", summary)
    _print_summary(summary)
    if summary["counts"]["scored"] != summary["counts"]["planned"]:
        print("Incomplete: rerun `suite run` with the same arguments to fill missing or invalid trials",
              file=sys.stderr)
        raise SystemExit(1)


def cmd_check(args):
    status = 0
    for folder in args.submissions:
        report = lb.validate_submission(folder, git_repo=args.git_repo, git_ref=args.git_ref)
        for message in report["errors"]:
            print(f"ERROR {folder}: {message}")
        for message in report["warnings"]:
            print(f"WARNING {folder}: {message}")
        if not report["errors"]:
            print(f"OK {folder}")
        status |= bool(report["errors"])
    raise SystemExit(status)


def cmd_manifest(args):
    """Print the candidate stream of a track: (task, suite, candidate, seed) in evaluation order."""
    rows = lb.candidates(args.track)
    text = "".join(lb._canonical(row) + "\n" for row in rows)
    if args.output:
        Path(args.output).write_text(text)
        print(f"{len(rows)} candidates for {sum(p['trials'] for p in lb.manifest(args.track))} planned trials")
    else:
        sys.stdout.write(text)


def cmd_export_source(args):
    report = lb.export_source(args.output, args.commit)
    print(json.dumps(report, indent=2))
    print(f"Unpack with: tar -xzf {Path(args.output).name}  (creates {report['directory']}/); "
          "run the suite from that directory; git is not needed there", file=sys.stderr)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        split = argv.index("--")
        argv, passthrough = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(prog="python -m handson.evaluation.suite", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run every planned trial of a track (resumable)")
    run.add_argument("--track", choices=sorted(lb.TRACKS), required=True)
    run.add_argument("--output", required=True, help="Run directory; rerun the same command to resume")
    run.add_argument("--previous", nargs="+", metavar="RUN",
                     help="Earlier run directories of this track (other shards, a run started with an older "
                          "commit); their decided candidates are not run again")
    run.add_argument("--tasks", help="Comma-separated subset for debugging; a submission needs all tasks")
    run.add_argument("--shard", help="i/n: run every n-th task starting at i (several machines, one directory each)")
    run.add_argument("--gpus", help="Comma-separated CUDA device indices; default: inherit the environment")
    run.add_argument("--per-gpu", type=int, default=1, help="Concurrent episodes per GPU")
    run.add_argument("--max-attempts", type=int, default=3,
                     help="Attempts per candidate with one evaluator commit; only errors are retried "
                          "(a reset rejection skips to the next candidate)")
    run.add_argument("--timeout", type=float, default=0, help="Seconds before an attempt is killed (0: none)")
    run.add_argument("--keep-scene-cache", action="store_true",
                     help="Keep each completed episode's converted scene cache (deleted by default)")
    run.add_argument("--allow-dirty", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--dry-run", action="store_true", help="Print evaluator commands and exit")
    summarize = sub.add_parser("summarize", help="Write results.jsonl and summary.json from run directories")
    summarize.add_argument("runs", nargs="+", help="Run directories of one track (shards may be combined)")
    summarize.add_argument("--out", help="Output directory, e.g. leaderboard/submissions/<id>")
    check = sub.add_parser("check", help="Validate submission directories")
    check.add_argument("submissions", nargs="+")
    check.add_argument("--git-repo", help="HandsOn checkout used to verify the evaluator commit")
    check.add_argument("--git-ref", help="Branch the evaluator commit must be on, e.g. origin/main")
    show = sub.add_parser("manifest", help="Print the ordered candidate seeds of a track")
    show.add_argument("--track", choices=sorted(lb.TRACKS), required=True)
    show.add_argument("--output")
    export = sub.add_parser("export-source",
                            help="Pack a commit with HANDSON_SOURCE.json for machines without git")
    export.add_argument("--commit", default="HEAD")
    export.add_argument("--output", required=True, help="Archive path, e.g. handson-<commit>.tar.gz")
    args = parser.parse_args(argv)
    if args.command != "run" and passthrough:
        parser.error("evaluator arguments after -- only apply to `run`")
    if args.command == "run":
        if args.per_gpu < 1 or args.max_attempts < 1:
            parser.error("--per-gpu and --max-attempts must be positive")
        cmd_run(args, _passthrough(passthrough))
    else:
        dict(summarize=cmd_summarize, check=cmd_check, manifest=cmd_manifest,
             **{"export-source": cmd_export_source})[args.command](args)


if __name__ == "__main__":
    main()
