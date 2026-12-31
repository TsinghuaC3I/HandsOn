"""Raw evidence checks use synthetic text receipts only."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools import review_leaderboard_runtime as runtime


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class RuntimeReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.commit = "a" * 40
        self.suite = dict(protocol="example", track="multi_task",
                          evaluators=[dict(git_commit=self.commit, git_dirty=False)])
        write(self.root / "SUITE.json", self.suite)
        write(self.root / "summary.json", self.suite)
        self.attempt = self.root / "trials/t01/003/attempt_01"
        self.episode = self.attempt / "episode"
        record = dict(task="t01", seed=12, steps=33, success=True)
        write(self.episode / "RESULT.json", record)
        self.row = dict(record, candidate=3, scored_attempt="attempt_01", status="scored",
                        evaluator_commit=self.commit,
                        execution=dict(transport="http_physical_eef52", action_horizon=16,
                                       history_frames=1, history_stride=4, render_stride=4),
                        result_sha256=hashlib.sha256((self.episode / "RESULT.json").read_bytes()).hexdigest())
        write(self.attempt / "ATTEMPT.json", dict(task="t01", seed=12, candidate=3,
                                                evaluator_commit=self.commit, exit_code=0))
        write(self.episode / "JOB.json", dict(policy_probe=self.row["execution"], benchmark=dict(render_stride=4)))
        write(self.episode / "RENDERING.json", {"room": {"profile": {"spp": 32}}})
        self.initial = self.episode / "camera_initial_000.json"
        self.final = self.episode / "camera_frame_00033_000.json"
        for path in (self.initial, self.final):
            write(path, dict(renders_per_view=6))
        self.console = self.attempt / "console.txt"
        self.console.write_text("[INFO][AppLauncher]: Loading experience file\n")
        self.results = self.root / "results.jsonl"
        write(self.results, self.row)

    def report(self):
        return runtime.audit(runtime.plan(self.root), [self.root])

    def test_plan_uses_scored_attempts_and_skips_rejections(self):
        rows = [dict(self.row, status="reset_rejected", candidate=0), self.row,
                dict(self.row, candidate=6), dict(self.row, candidate=9), dict(self.row, task="t02")]
        self.results.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(runtime.plan(self.root)["samples"], [rows[1], rows[3], rows[4]])
        self.assertEqual(runtime.plan(self.root, exhaustive=True)["samples"], rows[1:])

    def test_clean_receipts_still_require_manual_review(self):
        report = self.report()
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["inspected"], 1)
        self.assertTrue(report["manual_review_required"])

    def test_console_overrides_survive_nominal_receipts(self):
        self.console.write_text("app ready\nSPEED_SPP [32, 32, 32] [8, 8, 8]\n"
                                "FRAME initial mode split calls 18\nFRAME frame_00016 mode split calls 3\n")
        found = "\n".join(self.report()["findings"])
        self.assertIn("console.txt:2", found)
        self.assertIn("console.txt:4", found)
        self.assertNotIn("console.txt:3", found)

    def test_worker_and_render_evidence(self):
        write(self.root / "SUITE.json", dict(self.suite, kit_reuse=True, spp=8))
        self.console.write_text("worker continued\n")
        write(self.final, dict(renders_per_view=dict(main=1, left=1, right=1), render_calls=3))
        write(self.episode / "RENDERING.json", {"room": {"profile": {"spp": 8}}})
        found = "\n".join(self.report()["findings"])
        for phrase in ("kit_reuse", "SUITE.json.spp", "worker startup", "camera_frame_00033", "32 SPP"):
            self.assertIn(phrase, found)

    def test_missing_or_ambiguous_evidence(self):
        self.initial.unlink()
        self.assertEqual(self.report()["inspected"], 0)
        self.assertIn("camera_initial", str(self.report()["findings"]))
        (self.root / "runs/t01/003/attempt_01").mkdir(parents=True)
        self.assertIn("found 2", str(self.report()["findings"]))
        write(self.results, dict(self.row, scored_attempt="attempt_02"))
        self.assertIn("found 0", str(self.report()["findings"]))

    def test_mismatched_identity_and_execution(self):
        write(self.attempt / "ATTEMPT.json", dict(task="t01", candidate=3, seed=11, evaluator_commit="b" * 40,
                                                exit_code=0, source_kit=dict(spp=8)))
        write(self.episode / "RESULT.json", {})
        write(self.episode / "JOB.json", {"benchmark": {"render_stride": 1}})
        found = "\n".join(self.report()["findings"])
        for phrase in ("seed mismatch", "evaluator_commit mismatch", "source_kit.spp",
                       "hash mismatch", "execution settings"):
            self.assertIn(phrase, found)

    def test_reject_linked_receipt(self):
        self.initial.unlink()
        self.initial.symlink_to(self.final)
        self.assertIn("regular file", str(self.report()["findings"]))

    def test_legacy_layout_and_commit(self):
        write(self.root / "SUITE.json", dict(protocol="example", track="multi_task",
                                           evaluator=self.suite["evaluators"][0]))
        write(self.attempt / "ATTEMPT.json", dict(task="t01", trial=3, seed=12, exit_code=0))
        self.assertEqual(self.report()["findings"], [])
        (self.root / "trials").rename(self.root / "runs")
        self.assertEqual(self.report()["findings"], [])
        write(self.root / "SUITE.json", dict(self.suite, evaluators=[]))
        self.assertIn("evaluator commit missing", str(self.report()["findings"]))
