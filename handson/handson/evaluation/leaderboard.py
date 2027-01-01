"""HandsOn leaderboard protocol ``handson-eval-v1.2`` and v1 submission validation.

Public candidate seeds, reset-rejection skipping, scoring and submission checks.
This module uses only the standard library, PyYAML and the lightweight task
registry, so submissions can be checked in CI without Isaac Sim.

Each task has one public, ordered stream of candidate seeds. A run evaluates
candidates in order and skips a candidate only when the native reset rejects
it before the policy acts (``RecordingOriginStabilityError``), until the task
has its planned number of trials. Different GPUs or drivers may reject
different candidates, so the accepted seeds can differ slightly between runs;
every skipped candidate is recorded with its evidence.
"""
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

# Major versions identify dataset generations. The v1.2 instructions still
# use the original PhysX/Wuji1 data and the same public candidates.
PROTOCOL = "handson-eval-v1.2"
# The seed namespace is shared by both protocols. A new language bank must not
# reshuffle the candidates used to compare checkpoints.
SEED_NAMESPACE = "handson-eval-v1"
SEED_MASK = 0x7FFFFFFF
# PUBLIC_UNIVERSE_SHA256 covers the first 100 candidates of every task.
UNIVERSE_CANDIDATES = 100
# A task may examine up to this multiple of its planned trials before the run stops.
CANDIDATE_FACTOR = 2
# repr() prefix of the native error raised when a reset cannot reach its controlled origin.
RESET_REJECTION = "RecordingOriginStabilityError("
SUITE_SIZES = {"core": 50, "transfer": 16}
SUITE_LABELS = {"core": "Core-50", "transfer": "Transfer-16"}
TRACKS = {
    "multi_task": dict(
        label="Multi-task policy", trials=dict(core=100, transfer=50), ranked_overall=True,
        description="One checkpoint and one inference procedure for all 66 tasks."),
    "single_task": dict(
        label="Single-task policies", trials=dict(core=100), ranked_overall=False,
        description="One checkpoint per Core-50 task; reported on Core-50 only."),
    "zero_shot": dict(
        label="Zero-shot controller", trials=dict(core=10, transfer=10), ranked_overall=True,
        description="No HandsOn demonstrations or finetuning, e.g. prompted foundation-model agents."),
}
TRANSPORTS = ("openpi_websocket", "http_physical_eef52")
STATE_HISTORY_FIELDS = {"state_history_frames": 2, "state_history_stride": 1}  # minimum values when enabled
MODEL_TYPES = ("VLA", "WAM", "DP", "IL", "VLM", "LLM", "Agent", "RL", "Other")
# Digest of the first 100 public (task, candidate, seed) triples of all 66 tasks.
PUBLIC_UNIVERSE_SHA256 = "b374ad0c2d0bfae1d93f8ecf8034c948f3c5a97fa4edda3aa15c96a91f9e464d"
# Files whose contents define seeds, settings, language, budgets and cameras.
# Changing any of them requires a new protocol version.
_V1_FILES = {
    "evaluation/budgets.json": "42673e672a186b071c265ba42b2a63cb33d89579ec03e668e0090c193ee85076",
    "evaluation/settings.json": "beaf08faf21ccba553d8524c65e97399ab17ec6baa8436a5d1df969e07b2cc88",
    "evaluation/camera_contract.json": "a12ce4790c60c60513518c307f467e4abba1cccd209a2934001a2864ecc722ed",
    "evaluation/paper_camera_contracts.json": "fdf1da4cb13df402ef7b7256d9447d13ebf6dfb33f20c6ebfcf0f088c8aa76bc",
    "tasks/assets/goals.json": "a769561b5ef20481ed6897cffefb1a3508f0b4f90a70693975667b695c75de79",
    "tasks/assets/language_bank.json": "5d6d52c55c037c7eaa396e5a490b5d65bf8cda778f6d801ad8b62c46b8b83a2d",
    "tasks/assets/native_contracts.json": "a9089a74840580c0bbbc6b5048affaaead08a2ec557d4b39975582f0ce27e965",
    "tasks/assets/task_checkpoint_names.json": "3cbea3052dfa78917528932f002a813e4cf05c51a6e582b4fa7ac341f98204e6",
}
PROTOCOL_FILE_SHA256 = {
    **_V1_FILES,
    "tasks/assets/goals.json": "705d19f02a504a55f35b8ca061f027973613849a28704d8235b2cfd66f9661eb",
    "tasks/assets/language_bank.json": "d6b57cb154ea720b0da590bb1c57e3ab23b766910b98a1c84d3c50f03efb85f2",
}
PROTOCOL_FILES = {"handson-eval-v1": _V1_FILES, PROTOCOL: PROTOCOL_FILE_SHA256}
PACKAGE = Path(__file__).resolve().parents[1]
SUBMISSION_ID = re.compile(r"^[0-9]{8}_[a-z0-9][a-z0-9-]*_[a-z0-9][a-z0-9.-]*$")
ROW_FIELDS = ("task", "suite", "trial", "candidate", "seed", "status", "success", "reason", "attempts",
              "scored_attempt", "stop_reason", "steps", "goal_id", "prompt_variant", "setting_id",
              "execution", "evaluator_commit", "result_sha256")
# results.jsonl row statuses. Only planned trials (scored, invalid, missing) enter the score.
TRIAL_STATUSES = ("scored", "invalid", "missing")
SKIPPED = "reset_rejected"


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------- trial lists
def catalog():
    """Return sorted (task, suite) pairs for the 66 released tasks."""
    from ..tasks.registry import TASKS
    rows = sorted((name, spec.split) for name, spec in TASKS.items())
    counts = {suite: sum(1 for _, split in rows if split == suite) for suite in SUITE_SIZES}
    if counts != SUITE_SIZES:
        raise ValueError(f"Task catalog has {counts}, expected {SUITE_SIZES}")
    return rows


def _seed(digest):
    return int.from_bytes(digest[:4], "big") & SEED_MASK


def public_seed(task, candidate):
    """Seed of the task's candidate ``candidate`` (0, 1, 2, ...); unchanged since the first v1 release."""
    payload = _canonical([SEED_NAMESPACE, "public", task, int(candidate)]).encode()
    return _seed(hashlib.sha256(payload).digest())


def public_universe_sha256():
    lines = [_canonical(dict(task=task, trial=i, seed=public_seed(task, i)))
             for task, _ in catalog() for i in range(UNIVERSE_CANDIDATES)]
    return sha256_text("\n".join(lines))


def verify_public_universe():
    actual = public_universe_sha256()
    if actual != PUBLIC_UNIVERSE_SHA256:
        raise ValueError(f"Public {PROTOCOL} candidates changed ({actual}); task names or seeding differ")


def manifest(track, *, protocol=PROTOCOL):
    """Per-task plan of a track: planned trials and the candidate budget."""
    if protocol not in PROTOCOL_FILES:
        raise ValueError(f"Unknown protocol {protocol!r}")
    if track not in TRACKS:
        raise ValueError(f"Unknown track {track!r}; choose one of {sorted(TRACKS)}")
    verify_public_universe()
    plan = TRACKS[track]["trials"]
    return [dict(protocol=protocol, track=track, task=task, suite=suite, trials=plan[suite],
                 max_candidates=CANDIDATE_FACTOR * plan[suite])
            for task, suite in catalog() if suite in plan]


def candidates(track):
    """Every candidate a track may examine, in order: (task, suite, candidate, seed) rows."""
    return [dict(task=row["task"], suite=row["suite"], candidate=i, seed=public_seed(row["task"], i))
            for row in manifest(track) for i in range(row["max_candidates"])]


def manifest_sha256(rows):
    return sha256_text("\n".join(_canonical(row) for row in rows))


# ------------------------------------------------------------ evaluator identity
SOURCE_MANIFEST = "HANDSON_SOURCE.json"
SOURCE_SCOPE = "handson"


def protocol_file_hashes(package=None):
    package = Path(package or PACKAGE)
    return {rel: hashlib.sha256((package / rel).read_bytes()).hexdigest() for rel in PROTOCOL_FILE_SHA256}


def _blob_sha1(path):
    """Git blob id of a working-tree file (symlinks hash their target, as in git)."""
    data = os.readlink(path).encode() if os.path.islink(path) else Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _run_git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout


def _git_checkout(root):
    """Commit and dirty flag when ``root`` itself is a git checkout and git is on PATH."""
    try:
        top, commit = _run_git(root, "rev-parse", "--show-toplevel", "HEAD").splitlines()
        if Path(top).resolve() != Path(root).resolve():
            return None  # an exported tree inside some other repository
        status = _run_git(root, "status", "--porcelain", "--untracked-files=no", "--", SOURCE_SCOPE)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None
    return commit, bool(status.strip())


def _commit_protocol(root, commit):
    """Match the actual frozen files at a Git revision, independently of submission metadata."""
    files = {}
    for name in PROTOCOL_FILE_SHA256:
        blob = subprocess.run(["git", "-C", str(root), "cat-file", "blob",
                               f"{commit}:handson/handson/{name}"], capture_output=True)
        if blob.returncode:
            raise ValueError(f"Missing protocol file {name} at {commit}")
        files[name] = hashlib.sha256(blob.stdout).hexdigest()
    for protocol, frozen in PROTOCOL_FILES.items():
        if files == frozen:
            return protocol
    raise ValueError(f"No supported protocol matches the files at {commit}")


def source_manifest(root, commit="HEAD"):
    """Blob ids of every tracked file under handson/ at ``commit`` (requires git)."""
    full = _run_git(root, "rev-parse", f"{commit}^{{commit}}").strip()
    files = {}
    for entry in _run_git(root, "ls-tree", "-r", "-z", full, "--", SOURCE_SCOPE).split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, kind, sha = meta.split()
        if kind != "blob":
            raise ValueError(f"{path}: submodules are not supported in an exported evaluator")
        files[path] = sha
    return dict(schema="handson_source_manifest_v1", protocol=_commit_protocol(root, full),
                git_commit=full, scope=SOURCE_SCOPE + "/",
                files_sha256=sha256_text(_canonical(files)), files=files)


def verify_source_manifest(root):
    """Compare an exported tree with its HANDSON_SOURCE.json; return (commit, mismatched paths)."""
    root = Path(root)
    data = json.loads((root / SOURCE_MANIFEST).read_text())
    files = data.get("files")
    if (data.get("schema") != "handson_source_manifest_v1" or data.get("protocol") != PROTOCOL
            or not isinstance(files, dict)
            or data.get("files_sha256") != sha256_text(_canonical(files))
            or not re.fullmatch(r"[0-9a-f]{40}", str(data.get("git_commit")))):
        raise ValueError(f"{root / SOURCE_MANIFEST} is not a valid source manifest")
    mismatched = [path for path, sha in sorted(files.items())
                  if not (root / path).is_file() or _blob_sha1(root / path) != sha]
    return data["git_commit"], mismatched


def identify_source(root=None):
    """Find the evaluator commit: from git, or from a verified HANDSON_SOURCE.json export.

    Cluster nodes often have no git binary. ``suite export-source`` packs a commit with
    a manifest of blob ids; every listed file is re-hashed here, so ``git_dirty`` has
    the same meaning as ``git status`` on the tracked files under handson/.
    """
    root = Path(root or PACKAGE.parents[1])
    checkout = _git_checkout(root)
    if checkout is not None:
        return dict(git_commit=checkout[0], git_dirty=checkout[1], check="git", mismatched=[])
    if (root / SOURCE_MANIFEST).is_file():
        commit, mismatched = verify_source_manifest(root)
        return dict(git_commit=commit, git_dirty=bool(mismatched), check="source_manifest", mismatched=mismatched)
    return dict(git_commit=None, git_dirty=None, check=None, mismatched=[])


def evaluator_identity(source=None):
    """Git commit and protocol-file hashes of the evaluator that runs the trials."""
    source = source or identify_source()
    return dict(protocol=PROTOCOL, git_commit=source["git_commit"], git_dirty=source["git_dirty"],
                protocol_files=protocol_file_hashes())


def export_source(output, commit="HEAD", root=None):
    """Write ``<output>.tar.gz``: ``git archive`` of ``commit`` plus HANDSON_SOURCE.json."""
    import gzip
    import shutil
    import tarfile
    import tempfile
    root = Path(root or PACKAGE.parents[1])
    data = source_manifest(root, commit)
    prefix = f"handson-{data['git_commit'][:12]}"
    output = Path(output)
    with tempfile.TemporaryDirectory() as scratch:
        tar_path = Path(scratch) / "source.tar"
        subprocess.run(["git", "-C", str(root), "archive", "--format=tar", f"--prefix={prefix}/",
                        "-o", str(tar_path), data["git_commit"]], check=True)
        manifest_path = Path(scratch) / SOURCE_MANIFEST
        manifest_path.write_text(json.dumps(data, indent=1) + "\n")
        with tarfile.open(tar_path, "a") as archive:
            info = archive.gettarinfo(str(manifest_path), arcname=f"{prefix}/{SOURCE_MANIFEST}")
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            info.mode = 0o644
            with open(manifest_path, "rb") as handle:
                archive.addfile(info, handle)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(tar_path, "rb") as source, gzip.open(output, "wb", compresslevel=1) as target:
            shutil.copyfileobj(source, target, 1 << 20)
    return dict(output=str(output), directory=prefix, git_commit=data["git_commit"], files=len(data["files"]),
                sha256=hashlib.sha256(output.read_bytes()).hexdigest())


# ---------------------------------------------------------------- run results
def trial_dir(run, task, candidate):
    """Directory of one candidate; candidate ``i`` uses the seed ``public_seed(task, i)``."""
    return Path(run) / "trials" / task / f"{int(candidate):03d}"


def _runs(run):
    return [Path(r) for r in run] if isinstance(run, (list, tuple)) else [Path(run)]


def run_root(attempt):
    """Run directory that holds ``<run>/trials/<task>/<candidate>/attempt_NN``."""
    return Path(attempt).parents[3]


def attempt_dirs(run, task, candidate):
    """Attempts of one candidate in one run directory or across several (shards, resumed runs)."""
    found = []
    for root in _runs(run):
        folder = trial_dir(root, task, candidate)
        if folder.is_dir():
            found.extend(sorted(p for p in folder.glob("attempt_[0-9][0-9]") if p.is_dir()))
    return found


def attempt_complete(path):
    """An attempt directory holds the runner's console log and the evaluator's ``episode`` output."""
    episode = path / "episode"
    return (episode / "RESULT.json").is_file() and not (episode / "ERROR.json").exists()


def _load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def attempt_state(path):
    """``complete``, ``reset_rejected`` or ``error`` for a finished attempt.

    A reset rejection is the native ``RecordingOriginStabilityError`` raised before
    the episode origin is recorded, so the policy never received an observation.
    Every other unfinished attempt is an error and may be retried.
    """
    if attempt_complete(path):
        return "complete"
    episode = path / "episode"
    error = _load(episode / "ERROR.json")
    if str(error.get("error", "")).startswith(RESET_REJECTION) and not (episode / "RECORDING_ORIGIN.json").exists():
        return SKIPPED
    return "error"


def candidate_state(run, task, candidate):
    """``(accepted | rejected | open, deciding attempt)``: the first completed or reset-rejected attempt decides."""
    decisive = [(state, attempt) for attempt in attempt_dirs(run, task, candidate)
                if (state := attempt_state(attempt)) in ("complete", SKIPPED)]
    if not decisive:
        return "open", None
    if len({run_root(attempt) for _, attempt in decisive}) > 1:
        raise ValueError(f"{task} candidate {candidate} was decided in several run directories")
    state, attempt = decisive[0]
    return ("accepted" if state == "complete" else "rejected"), attempt


def assign(run, plan):
    """Walk one task's candidates in order, skipping reset rejections, until its trials are filled.

    Returns ``(trials, rejected, next_candidate)``: the candidate index of each planned
    trial in order, the skipped candidates, and the first candidate not examined.
    Open candidates (not yet run, or only errors so far) hold their trial slot.
    """
    trials, rejected, candidate = [], [], 0
    while len(trials) < plan["trials"] and candidate < plan["max_candidates"]:
        state, _ = candidate_state(run, plan["task"], candidate)
        (rejected if state == "rejected" else trials).append(candidate)
        candidate += 1
    return trials, rejected, candidate


def _execution(job):
    probe = job.get("policy_probe", {})
    # Leave older rows byte-for-byte unchanged, including their results digest.
    return dict(transport=probe.get("transport"), action_horizon=probe.get("action_horizon"),
                history_frames=probe.get("history_frames", 1), history_stride=probe.get("history_stride"),
                render_stride=job.get("benchmark", {}).get("render_stride"),
                **{key: probe[key] for key in STATE_HISTORY_FIELDS if key in probe})


def _attempt_commit(attempt, defaults):
    """Evaluator commit of an attempt. Attempts written before the runner recorded it
    belong to the first evaluator of their run directory (``defaults``: run path -> commit)."""
    recorded = _load(attempt / "ATTEMPT.json").get("evaluator_commit")
    if recorded or not isinstance(defaults, dict):
        return recorded or defaults
    return defaults.get(str(run_root(attempt)))


def _blank(plan, trial, candidate):
    return dict(task=plan["task"], suite=plan["suite"], trial=trial, candidate=candidate,
                seed=None if candidate is None else public_seed(plan["task"], candidate),
                status="missing", success=None, reason="no completed attempt", attempts=0, scored_attempt=None,
                stop_reason=None, steps=None, goal_id=None, prompt_variant=None, setting_id=None, execution=None,
                evaluator_commit=None, result_sha256=None)


def _matches_instruction(episode, task, seed, job, receipt):
    """Check the public draw against the prompt actually recorded by the policy runner."""
    from ..tasks.language import sample
    if "paper_trial" in job or "paper_trial_index" in job.get("policy_probe", {}):
        return False
    try:
        expected = sample(task, receipt["goal"], seed)
    except (AssertionError, KeyError, ValueError):
        return False
    return (all(receipt.get(key) == value for key, value in expected.items())
            and job.get("policy_probe", {}).get("prompt") == expected["prompt"]
            and _load(episode / "policy_000" / "PROTOCOL.json").get("prompt") == expected["prompt"])


def collect_row(run, plan, trial, candidate, defaults=None):
    """One planned trial: the first completed attempt of its candidate is the scored one."""
    row = _blank(plan, trial, candidate)
    task, seed = plan["task"], row["seed"]
    attempts = attempt_dirs(run, task, candidate)
    row["attempts"] = len(attempts)
    done = next((p for p in attempts if attempt_complete(p)), None)
    if done is None:
        return row
    episode = done / "episode"
    raw = (episode / "RESULT.json").read_bytes()
    result, job = json.loads(raw), _load(episode / "JOB.json")
    prompt, setting = _load(episode / "PROMPT.json"), _load(episode / "SETTING_SELECTION.json")
    checks = [
        (result.get("task") == task, "result task differs from the planned trial"),
        (result.get("seed") == seed, "result seed differs from the candidate seed"),
        (result.get("protocol") == "handson_native_eef52", "not a native EEF52 evaluation"),
        (result.get("physics_backend") == "physx", "not the PhysX backend"),
        (result.get("paper_physics_protocol") is True, "paper physics protocol disabled"),
        (result.get("diagnostic_only") is False, "diagnostic run, not a policy rollout"),
        (result.get("counts_as_formal_trial") is True, "not a formal trial (bounded or diagnostic run)"),
        (result.get("complete_evaluation_episode") is True, "episode did not complete"),
        (isinstance(result.get("success"), bool), "no native success outcome"),
        (result.get("paper_variant") is None, "historical paper variant selected"),
    ]
    if plan["protocol"] == PROTOCOL:
        checks.append((_matches_instruction(episode, task, seed, job, prompt),
                       "recorded instruction differs from the public language draw"))
    failed = [message for ok, message in checks if not ok]
    row.update(scored_attempt=done.name, stop_reason=result.get("stop_reason"), steps=result.get("steps"),
               goal_id=prompt.get("goal_id"), prompt_variant=prompt.get("prompt_variant"),
               setting_id=setting.get("setting_id"), execution=_execution(job),
               evaluator_commit=_attempt_commit(done, defaults),
               result_sha256=hashlib.sha256(raw).hexdigest())
    if failed:
        row.update(status="invalid", reason="; ".join(failed))
    else:
        row.update(status="scored", success=result["success"], reason=None)
    return row


def rejected_row(run, plan, candidate, attempt, defaults=None):
    """A skipped candidate: its reset was rejected before the policy acted. It is not scored."""
    row = _blank(plan, None, candidate)
    error = _load(attempt / "episode" / "ERROR.json")
    phase = (error.get("diagnostics") or {}).get("failure_phase")
    row.update(status=SKIPPED, reason=f"native reset rejected ({phase or 'unspecified phase'})",
               attempts=len(attempt_dirs(run, plan["task"], candidate)), scored_attempt=attempt.name,
               evaluator_commit=_attempt_commit(attempt, defaults),
               result_sha256=hashlib.sha256((attempt / "episode" / "ERROR.json").read_bytes()).hexdigest())
    return row


def collect_task(run, plan, defaults=None):
    """results.jsonl rows of one task in candidate order; trials the budget could not fill are missing."""
    trials, rejected, _ = assign(run, plan)
    rows = []
    for candidate in sorted(trials + rejected):
        if candidate in rejected:
            rows.append(rejected_row(run, plan, candidate, candidate_state(run, plan["task"], candidate)[1],
                                     defaults))
        else:
            rows.append(collect_row(run, plan, trials.index(candidate), candidate, defaults))
    for trial in range(len(trials), plan["trials"]):
        rows.append(dict(_blank(plan, trial, None), reason="candidate budget exhausted by reset rejections"))
    return rows


def results_text(rows):
    return "".join(_canonical({key: row[key] for key in ROW_FIELDS}) + "\n" for row in rows)


# -------------------------------------------------------------------- scoring
def _rate(successes, trials):
    return round(successes / trials, 6) if trials else None


def _macro(task_rows):
    if not task_rows:
        return None
    rates = [row["successes"] / row["planned"] for row in task_rows]
    mean = sum(rates) / len(rates)
    variance = sum(p * (1 - p) / row["planned"] for p, row in zip(rates, task_rows)) / len(rates) ** 2
    half = 1.96 * math.sqrt(variance)
    return dict(tasks=len(task_rows), planned=sum(r["planned"] for r in task_rows),
                successes=sum(r["successes"] for r in task_rows), rate=round(mean, 6),
                percent=round(100 * mean, 2), ci95_percent=[round(100 * max(0.0, mean - half), 2),
                                                           round(100 * min(1.0, mean + half), 2)])


def score(rows, track):
    """Task-macro rates over planned trials. Missing and invalid trials count as failures;
    reset-rejected candidates are skipped and only counted."""
    tasks = {}
    for row in rows:
        entry = tasks.setdefault(row["task"], dict(task=row["task"], suite=row["suite"], planned=0,
                                                   scored=0, successes=0, reset_rejected=0))
        if row["status"] == SKIPPED:
            entry["reset_rejected"] += 1
            continue
        entry["planned"] += 1
        entry["scored"] += row["status"] == "scored"
        entry["successes"] += row["status"] == "scored" and row["success"] is True
    task_rows = sorted(tasks.values(), key=lambda row: (row["suite"], row["task"]))
    for row in task_rows:
        row["rate"] = _rate(row["successes"], row["planned"])
    suites = {suite: _macro([row for row in task_rows if row["suite"] == suite])
              for suite in TRACKS[track]["trials"]}
    overall = _macro(task_rows) if TRACKS[track]["ranked_overall"] else None
    return dict(suites=suites, overall=overall, tasks=task_rows)


def build_summary(rows, track, evaluators, manifest_digest=None, *, protocol=PROTOCOL):
    trials = [row for row in rows if row["status"] != SKIPPED]
    statuses = {status: sum(row["status"] == status for row in trials) for status in TRIAL_STATUSES}
    executions = {_canonical(row["execution"]) for row in trials if row["execution"] is not None}
    execution = json.loads(executions.pop()) if len(executions) == 1 else None
    summary = dict(
        schema="handson_submission_summary_v2", protocol=protocol, track=track,
        manifest_sha256=manifest_digest or manifest_sha256(manifest(track, protocol=protocol)),
        results_sha256=sha256_text(results_text(rows)), evaluators=evaluators,
        execution=execution, consistent_execution=len(executions) == 0 and execution is not None,
        counts=dict(planned=len(trials), **statuses,
                    successes=sum(row["status"] == "scored" and row["success"] is True for row in trials),
                    reset_rejected=len(rows) - len(trials),
                    retried_trials=sum(row["attempts"] > 1 for row in trials),
                    attempts=sum(row["attempts"] for row in rows)),
    )
    summary.update(score(rows, track))
    return summary


# ----------------------------------------------------------------- submission
SUBMISSIONS_DIR = "leaderboard/submissions"
SUBMISSIONS_README = "README.md"
# A submission directory holds exactly these files.
SUBMISSION_FILES = ("metadata.yaml", "results.jsonl", "summary.json")
REQUIRED_METADATA = {
    ("protocol",): str, ("track",): str,
    ("submission", "team"): str, ("submission", "organization"): str, ("submission", "contact_email"): str,
    ("model", "name"): str, ("model", "version"): str, ("model", "type"): list,
    ("links", "artifacts"): str,
    ("training", "handson_data"): str, ("training", "external_data"): str, ("training", "pretrained_init"): str,
    ("training", "transfer16_data"): bool, ("training", "evaluation_feedback_used"): bool,
    ("interface", "transport"): str, ("interface", "action_horizon"): int,
    ("interface", "history_frames"): int, ("interface", "uses_task_identifier"): bool,
}
# The remaining fields of templates/metadata.yaml; any other key is rejected.
OPTIONAL_METADATA = {
    ("model", "parameters_billion"): "a positive number or null",
    ("interface", "state_history_frames"): "an integer greater than 1",
    ("interface", "state_history_stride"): "a positive integer",
    ("interface", "max_model_calls_per_trial"): "a positive integer or null",
    ("hardware",): "a string",
    ("notes",): "a string",
}
METADATA_SECTIONS = ("submission", "model", "links", "training", "interface")
LINK_FIELDS = ("report", "code", "checkpoint", "artifacts")  # each must be a public http(s) URL
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
ATTEMPT_NAME = re.compile(r"^attempt_[0-9]{2}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
EXECUTION_FIELDS = ("transport", "action_horizon", "history_frames", "history_stride", "render_stride")
# Row fields recorded only for a scored attempt; a skipped candidate leaves them null.
EPISODE_FIELDS = ("stop_reason", "steps", "goal_id", "prompt_variant", "setting_id", "execution")


def _get(data, path):
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _is_url(value):
    return isinstance(value, str) and re.match(r"^https?://\S+$", value) is not None


def _has_type(value, kind):
    """Exact YAML/JSON types: a boolean is not an integer and a string must not be blank."""
    if kind is bool or kind is int:
        return type(value) is kind
    if kind is str:
        return isinstance(value, str) and bool(value.strip())
    if kind is list:
        return isinstance(value, list) and bool(value)
    return isinstance(value, kind)


def _count(value, minimum=0, nullable=False):
    return (nullable and value is None) or (type(value) is int and value >= minimum)


def _state_history_errors(settings, path):
    if not any(key in settings for key in STATE_HISTORY_FIELDS):
        return []
    return [f"{path}.{key} must be {OPTIONAL_METADATA['interface', key]} when reporting state history"
            for key, minimum in STATE_HISTORY_FIELDS.items() if not _count(settings.get(key), minimum)]


def _valid_date(text):
    try:
        datetime.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    except ValueError:
        return False
    return True


def submission_folders(root):
    """Submission directories under ``root`` (leaderboard/submissions) and errors for anything else there.

    The folder holds only its README and one directory per submission, so a file placed
    directly in it can never pass the checks unnoticed.
    """
    root = Path(root)
    if not root.is_dir():
        return [], []
    folders, errors = [], []
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and not entry.is_symlink():
            folders.append(entry)
        elif entry.name != SUBMISSIONS_README:
            errors.append(f"{entry.name} is not a submission directory; put metadata.yaml, results.jsonl and "
                          f"summary.json in {SUBMISSIONS_DIR}/<YYYYMMDD_team_model>/")
    return folders, errors


def pull_request_scope_errors(changes):
    """Errors for a pull request's changed files, given as ``(status, path)`` pairs from git diff.

    A pull request that touches leaderboard/submissions changes exactly one submission
    directory and nothing else; the submissions README may change only on its own.
    """
    prefix = SUBMISSIONS_DIR + "/"
    inside = [path for _, path in changes if path.startswith(prefix)]
    if not inside:
        return []
    errors = []
    folders = sorted({path[len(prefix):].split("/", 1)[0] for path in inside if "/" in path[len(prefix):]})
    loose = sorted(path for path in inside if "/" not in path[len(prefix):])
    stray = [path for path in loose if path != prefix + SUBMISSIONS_README]
    if stray:
        errors.append(f"files added directly under {SUBMISSIONS_DIR}/ ({', '.join(stray[:3])}); "
                      f"a submission goes in {SUBMISSIONS_DIR}/<YYYYMMDD_team_model>/")
    if len(folders) > 1:
        errors.append(f"a pull request changes one submission directory, not {len(folders)} ({', '.join(folders[:3])})")
    elif folders:
        home = prefix + folders[0] + "/"
        outside = sorted(path for _, path in changes if not path.startswith(home) and path not in stray)
        if outside:
            errors.append(f"a submission pull request changes only {home}; it also changes "
                          f"{', '.join(outside[:3])}{' ...' if len(outside) > 3 else ''}")
    return errors


def _metadata_errors(metadata, track):
    """Exact schema of templates/metadata.yaml: known keys only, with the documented types."""
    errors = []
    for key, kind in REQUIRED_METADATA.items():
        if not _has_type(_get(metadata, key), kind):
            errors.append(f"metadata.{'.'.join(key)} must be a non-empty {kind.__name__}")
    known = set(REQUIRED_METADATA) | set(OPTIONAL_METADATA) | {("links", key) for key in LINK_FIELDS}
    for name, value in metadata.items():
        if name in METADATA_SECTIONS:
            if not isinstance(value, dict):
                errors.append(f"metadata.{name} must be a mapping")
                continue
            errors.extend(f"metadata.{name}.{key} is not a field of templates/metadata.yaml"
                          for key in value if (name, key) not in known)
        elif (name,) not in known:
            errors.append(f"metadata.{name} is not a field of templates/metadata.yaml")
    params = _get(metadata, ("model", "parameters_billion"))
    if params is not None and not (type(params) in (int, float) and params > 0):
        errors.append(f"metadata.model.parameters_billion must be {OPTIONAL_METADATA[('model', 'parameters_billion')]}")
    for key in (("hardware",), ("notes",)):
        if key[0] in metadata and metadata[key[0]] is not None and not isinstance(metadata[key[0]], str):
            errors.append(f"metadata.{key[0]} must be {OPTIONAL_METADATA[key]}")
    calls = _get(metadata, ("interface", "max_model_calls_per_trial"))
    if not _count(calls, 1, nullable=True):
        errors.append("metadata.interface.max_model_calls_per_trial must be a positive integer or null")
    elif track == "zero_shot" and calls is None:
        errors.append("zero_shot submissions must report interface.max_model_calls_per_trial")
    for key in ("action_horizon", "history_frames"):
        value = _get(metadata, ("interface", key))
        if type(value) is int and value < 1:
            errors.append(f"metadata.interface.{key} must be at least 1")
    if isinstance(metadata.get("interface"), dict):
        errors.extend(_state_history_errors(metadata["interface"], "metadata.interface"))
    email = _get(metadata, ("submission", "contact_email"))
    if isinstance(email, str) and email.strip() and not EMAIL.match(email.strip()):
        errors.append("metadata.submission.contact_email must be an email address")
    types = _get(metadata, ("model", "type"))
    if isinstance(types, list) and (not all(isinstance(t, str) and t in MODEL_TYPES for t in types)
                                    or len(set(types)) != len(types)):
        errors.append(f"metadata.model.type entries must be distinct values from {list(MODEL_TYPES)}")
    return errors


def _row_type_error(row):
    """Field types the checks below rely on; a row that fails them cannot be checked further."""
    if not isinstance(row["task"], str) or not isinstance(row["suite"], str) or not isinstance(row["status"], str):
        return "task, suite and status must be strings"
    for key in ("candidate", "trial", "seed"):
        if not _count(row[key], 0, nullable=True):
            return f"{key} must be a non-negative integer or null"
    if not _count(row["attempts"]):
        return "attempts must be a non-negative integer"
    if row["evaluator_commit"] is not None and not isinstance(row["evaluator_commit"], str):
        return "evaluator_commit must be a string or null"
    return None


def _row_shape_errors(row):
    """Status-specific fields of a scored trial or a skipped candidate, as the suite writes them."""
    status, errors = row["status"], []
    if status not in ("scored", SKIPPED):
        return errors  # missing and invalid trials are rejected on their own
    if row["candidate"] is None or row["seed"] is None:
        errors.append("candidate and seed must be recorded")
    if not _count(row["attempts"], 1):
        errors.append("attempts must be at least 1")
    if not (isinstance(row["scored_attempt"], str) and ATTEMPT_NAME.match(row["scored_attempt"])):
        errors.append("scored_attempt must name an attempt_NN directory")
    if not (isinstance(row["evaluator_commit"], str) and COMMIT.match(row["evaluator_commit"])):
        errors.append("evaluator_commit must be a 40-character git commit")
    if not (isinstance(row["result_sha256"], str) and SHA256.match(row["result_sha256"])):
        errors.append("result_sha256 must be a SHA-256 hex digest")
    if status == SKIPPED:
        if not (isinstance(row["reason"], str) and row["reason"].startswith("native reset rejected")):
            errors.append("a skipped candidate records its native reset rejection as the reason")
        set_fields = [key for key in EPISODE_FIELDS if row[key] is not None]
        if set_fields:
            errors.append(f"a skipped candidate has no episode, but sets {', '.join(set_fields)}")
        return errors
    if row["trial"] is None or type(row["success"]) is not bool or row["reason"] is not None:
        errors.append("a scored trial has a trial number, a boolean success and no reason")
    if not isinstance(row["stop_reason"], str) or not _count(row["steps"]):
        errors.append("a scored trial records its stop_reason and step count")
    if not all(row[key] is None or isinstance(row[key], str) for key in ("goal_id", "prompt_variant", "setting_id")):
        errors.append("goal_id, prompt_variant and setting_id must be strings or null")
    execution = row["execution"]
    if not (isinstance(execution, dict) and set(execution).difference(STATE_HISTORY_FIELDS) == set(EXECUTION_FIELDS)
            and isinstance(execution["transport"], str) and _count(execution["action_horizon"], 1)
            and _count(execution["history_frames"], 1) and _count(execution["history_stride"], 1, nullable=True)
            and _count(execution["render_stride"], 1, nullable=True)):
        errors.append(f"execution must have {list(EXECUTION_FIELDS)} with positive integer settings "
                      f"and no extra fields except {list(STATE_HISTORY_FIELDS)}")
    else:
        errors.extend(_state_history_errors(execution, "execution"))
    return errors


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).returncode == 0


def validate_submission(path, *, git_repo=None, git_ref=None):
    """Return ``dict(errors=[...], warnings=[...])`` for one submission directory."""
    import yaml
    path = Path(path)
    errors, warnings = [], []
    if not SUBMISSION_ID.match(path.name) or not _valid_date(path.name):
        errors.append("directory name must be YYYYMMDD_<team>_<model> (a real date) in lowercase letters, "
                      "digits, '-' or '.'")
    if not path.is_dir():
        return dict(errors=errors + [f"{path} is not a directory"], warnings=warnings)
    extra = sorted(entry.name for entry in path.iterdir() if entry.name not in SUBMISSION_FILES)
    if extra:
        errors.append(f"unexpected entries {extra}; a submission directory holds only {', '.join(SUBMISSION_FILES)}")
    files = {name: path / name for name in SUBMISSION_FILES}
    missing = [name for name, file in files.items() if not file.is_file()]
    if missing:
        return dict(errors=errors + [f"missing {', '.join(missing)}"], warnings=warnings)
    try:
        metadata = yaml.safe_load(files["metadata.yaml"].read_text())
        summary = json.loads(files["summary.json"].read_text())
        text = files["results.jsonl"].read_text()
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (yaml.YAMLError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return dict(errors=errors + [f"unreadable submission file: {exc}"], warnings=warnings)
    if not isinstance(metadata, dict):
        return dict(errors=errors + ["metadata.yaml must be a mapping"], warnings=warnings)
    track = metadata.get("track")
    errors.extend(_metadata_errors(metadata, track))
    protocol = metadata.get("protocol")
    if not isinstance(protocol, str) or protocol not in PROTOCOL_FILES:
        return dict(errors=errors + [f"metadata.protocol must be one of {sorted(PROTOCOL_FILES)}"], warnings=warnings)
    if not isinstance(summary, dict):
        return dict(errors=errors + ["summary.json must contain an object"], warnings=warnings)
    if track not in TRACKS:
        return dict(errors=errors + [f"metadata.track must be one of {sorted(TRACKS)}"], warnings=warnings)
    if _get(metadata, ("training", "transfer16_data")) is not False:
        errors.append("Transfer-16 tasks must not contribute training data (training.transfer16_data: false)")
    if _get(metadata, ("training", "evaluation_feedback_used")) is not False:
        errors.append("evaluation outcomes must not be used to train or tune the system")
    if _get(metadata, ("interface", "uses_task_identifier")) is not False:
        errors.append("the policy must not use the task identifier or seed to choose checkpoints, code or prompts")
    if _get(metadata, ("interface", "transport")) not in TRANSPORTS:
        errors.append(f"metadata.interface.transport must be one of {list(TRANSPORTS)}")
    if track == "zero_shot" and str(_get(metadata, ("training", "handson_data"))).strip().lower() != "none":
        errors.append("zero_shot submissions must not train on HandsOn data (training.handson_data: none)")
    for key, purpose in (("artifacts", "the raw run directories"), ("report", "a paper or technical report"),
                         ("code", "the inference code"),
                         ("checkpoint", "the evaluated weights, or the pinned API model version")):
        if not _is_url(_get(metadata, ("links", key))):
            errors.append(f"links.{key} must be a public http(s) URL to {purpose}")
    # Planned trials, skipped candidates and per-row fields.
    plans = {row["task"]: row for row in manifest(track, protocol=protocol)}
    position = {task: index for index, task in enumerate(plans)}
    by_task, shape = {}, []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != set(ROW_FIELDS):
            errors.append(f"results.jsonl line {index + 1} must have exactly the fields {list(ROW_FIELDS)}")
            return dict(errors=errors, warnings=warnings)
        problem = _row_type_error(row)
        if problem:
            errors.append(f"results.jsonl line {index + 1}: {problem}")
            return dict(errors=errors, warnings=warnings)
        shape.extend(f"results.jsonl line {index + 1} ({row['task']} candidate {row['candidate']}): {message}"
                     for message in _row_shape_errors(row))
        plan = plans.get(row["task"])
        if plan is None:
            errors.append(f"task {row['task']} is not in the {track} track")
            continue
        if row["suite"] != plan["suite"]:
            errors.append(f"{row['task']} belongs to {plan['suite']}, not {row['suite']}")
        if row["status"] not in TRIAL_STATUSES + (SKIPPED,):
            errors.append(f"{row['task']} candidate {row['candidate']} has unknown status {row['status']!r}")
        by_task.setdefault(row["task"], []).append(row)
    errors.extend(shape[:10])
    if len(shape) > 10:
        errors.append(f"... and {len(shape) - 10} more results.jsonl field errors")
    absent = sorted(set(plans) - set(by_task))
    if absent:
        errors.append(f"{len(absent)} planned tasks have no rows, e.g. {absent[0]}")
    for task, task_rows in by_task.items():
        plan = plans[task]
        examined = [row["candidate"] for row in task_rows if row["candidate"] is not None]
        if examined != list(range(len(examined))):
            errors.append(f"{task}: candidates must run in order from 0 without gaps (got {examined[:5]}...)")
        if len(examined) > plan["max_candidates"]:
            errors.append(f"{task}: {len(examined)} candidates exceed the budget of {plan['max_candidates']}")
        for row in task_rows:
            if row["candidate"] is not None and row["seed"] != public_seed(task, row["candidate"]):
                errors.append(f"{task} candidate {row['candidate']} has seed {row['seed']}, "
                              f"expected {public_seed(task, row['candidate'])}")
            if row["status"] == SKIPPED and (row["trial"] is not None or row["success"] is not None
                                            or row["candidate"] is None):
                errors.append(f"{task} candidate {row['candidate']}: a skipped candidate has no trial or outcome")
            if row["status"] != "missing" and not isinstance(row["evaluator_commit"], str):
                errors.append(f"{task} candidate {row['candidate']} does not record its evaluator commit")
        trial_numbers = [row["trial"] for row in task_rows if row["status"] != SKIPPED]
        if trial_numbers != list(range(plan["trials"])):
            errors.append(f"{task}: planned trials must be numbered 0..{plan['trials'] - 1} in candidate order")
        skipped = sum(row["status"] == SKIPPED for row in task_rows)
        if skipped > max(2, math.ceil(0.1 * plan["trials"])):
            warnings.append(f"{task}: {skipped} of {len(examined)} candidates were reset-rejected; "
                            "the maintainers re-check unusually frequent rejections")
    canonical = sorted(rows, key=lambda row: (position.get(row["task"], len(position)), row["candidate"] is None,
                                              row["candidate"] or 0, row["trial"] or 0))
    if rows != canonical:
        errors.append("rows must follow task and candidate order (python -m handson.evaluation.suite summarize)")
    unscored = [row for row in rows if row["status"] in ("invalid", "missing")]
    if unscored:
        errors.append(f"{len(unscored)} trials are missing or invalid; every planned trial needs a scored outcome")
    if text != results_text(rows):
        errors.append("results.jsonl is not in canonical form; regenerate it with the suite summarize command")
    # Evaluator identities and recomputed summary.
    if summary.get("protocol") != protocol or summary.get("track") != track:
        errors.append("summary.json protocol or track does not match metadata.yaml")
    evaluators = summary.get("evaluators")
    if not isinstance(evaluators, list) or not evaluators or not all(isinstance(e, dict) for e in evaluators):
        errors.append("summary.json must list the evaluator identities of the run")
        evaluators = []
    commits = set()
    for evaluator in evaluators:
        if evaluator.get("protocol") != protocol or evaluator.get("protocol_files") != PROTOCOL_FILES[protocol]:
            errors.append(f"evaluator protocol or protocol files differ from {protocol}")
        commit = evaluator.get("git_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            errors.append("an evaluator git_commit is missing; run the suite from a git checkout of HandsOn")
            continue
        commits.add(commit)
        if git_repo is not None:
            if not _git(git_repo, "cat-file", "-e", f"{commit}^{{commit}}"):
                errors.append(f"evaluator commit {commit} is not in the HandsOn repository")
            elif git_ref and not _git(git_repo, "merge-base", "--is-ancestor", commit, git_ref):
                errors.append(f"evaluator commit {commit} is not on {git_ref}")
            else:
                try:
                    if _commit_protocol(git_repo, commit) != protocol:
                        errors.append(f"evaluator commit {commit} does not match {protocol}")
                except ValueError as exc:
                    errors.append(str(exc))
        if evaluator.get("git_dirty") is not False:
            errors.append(f"the evaluator checkout at {commit[:12]} had local changes under handson/")
    unlisted = {row["evaluator_commit"] for row in rows if isinstance(row["evaluator_commit"], str)} - commits
    if unlisted:
        errors.append(f"rows use evaluator commits not listed in summary.json: {sorted(unlisted)[:3]}")
    recomputed = build_summary(rows, track, evaluators, protocol=protocol) if rows else None
    if recomputed is not None and recomputed != summary:
        changed = sorted(key for key in set(recomputed) | set(summary) if recomputed.get(key) != summary.get(key))
        errors.append(f"summary.json does not match results.jsonl (fields: {', '.join(changed)})")
    execution = summary.get("execution") or {}
    if not summary.get("consistent_execution"):
        errors.append("all trials must use one transport, horizon and history setting")
    for key in ("transport", "action_horizon", "history_frames", *STATE_HISTORY_FIELDS):
        if execution.get(key) != _get(metadata, ("interface", key)):
            errors.append(f"metadata.interface.{key} differs from the recorded execution ({execution.get(key)})")
    return dict(errors=errors, warnings=warnings)
