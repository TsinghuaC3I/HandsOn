#!/usr/bin/env python3
"""Index collector source and schema identities from the published 10k raw episodes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


SELECTION_SHA256 = "a9b2aa504d09fc8a26669a73cc18264d98b8f3e528cff42637c2cc113552d704"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect(source, selection):
    data = selection.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SELECTION_SHA256,
            "selection.jsonl does not match the published Newton/Wuji2 release")
    tasks = {}
    revisions = defaultdict(set)
    verified_sources = defaultdict(dict)
    counts = Counter()
    for row in map(json.loads, data.splitlines()):
        name, task_id = row["task_name"], row["task_id"]
        episode = source / row["source_relative_path"]
        manifest = json.loads((episode / "replay_manifest.json").read_bytes())
        schema_data = (episode / "recording_schema.json").read_bytes()
        recording = manifest["recording"]
        schema = json.loads(schema_data)["environment_schema"]
        require(manifest["task"]["name"] == name and recording["episode_id"] == row["episode_id"]
                and recording["dataset_generation"] == row["dataset_generation"]
                and recording["step_count"] == row["step_count"]
                and recording["newton_physical_replay_available"] is True,
                f"Episode identity or Newton drive targets disagree with selection: {episode.name}")
        require(manifest["assets"]["recording_schema"]["sha256"] == hashlib.sha256(schema_data).hexdigest(),
                f"Recording schema digest mismatch: {episode.name}")
        require(schema["name"] == "dexjoco.b03_newton_ground_truth" and schema["version"] in (3, 4),
                f"Unsupported environment schema {schema['name']} v{schema['version']}: {episode.name}")
        task = tasks.setdefault(name, {"task_id": task_id, "dataset_generation": row["dataset_generation"],
                                      "revisions": {}, "schemas": {}})
        require(task["task_id"] == task_id and task["dataset_generation"] == row["dataset_generation"],
                f"Inconsistent release task identity: {episode.name}")
        git = manifest["software"]["git"]
        commit = git["commit"]
        use_receipt = commit is None
        if use_receipt:
            receipt = json.loads((episode / "fourfinger_verified.json").read_bytes())
            provenance = receipt["provenance"]
            commit = provenance["source_commit"]
            digest = provenance["source_manifest_sha256"]
            require(git["status"] == "unavailable" and receipt["status"] == "accepted"
                    and receipt["seed"] == recording["episode_reset_seed"]
                    and receipt["frames"] == row["step_count"]
                    and receipt["saved_action_exactly_executed"] is True
                    and re.fullmatch(r"[0-9a-f]{64}", digest),
                    f"Invalid recorded source receipt: {episode.name}")
            require(verified_sources[name].setdefault(digest, commit) == commit,
                    f"Conflicting collector revisions for source manifest {digest}")
        else:
            require(type(git["dirty"]) is bool, f"Missing worktree provenance: {episode.name}")
        require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit),
                f"Missing collector revision: {episode.name}")
        stats = task["revisions"].setdefault(commit, {"episodes": 0, "dirty": 0})
        stats["episodes"] += 1
        stats["dirty"] += git["dirty"] is True
        if use_receipt:
            stats["verified_source_receipts"] = stats.get("verified_source_receipts", 0) + 1
        version = str(schema["version"])
        task["schemas"][version] = task["schemas"].get(version, 0) + 1
        counts[task_id] += 1
        revisions[commit].add(name)
    require(counts == {f"{i:02}": 200 for i in range(1, 51)} and len(tasks) == 50,
            "Expected 200 selected recordings in each of 50 tasks")
    return {
        "selection_sha256": SELECTION_SHA256,
        "tasks": tasks,
        "revisions": {key: sorted(value) for key, value in sorted(revisions.items())},
        "verified_sources": dict(verified_sources),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Extracted dataset root containing tasks/")
    parser.add_argument("--selection", type=Path, required=True, help="Released selection.jsonl")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("physics_collection.json"))
    args = parser.parse_args()
    result = collect(args.source, args.selection)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(result['tasks'])} tasks, {len(result['revisions'])} collector revisions: {args.output}")


if __name__ == "__main__":
    main()
