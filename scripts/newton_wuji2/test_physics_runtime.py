"""Run the snapshot integrity checks with a miniature release and no simulator."""
import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import physics_runtime as runtime


class MaterializeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bundle = self.root / "physics.zip"
        self.cache = self.root / "cache"
        self.commit, self.tasks = next(iter(runtime.SUPPORTED_REVISIONS.items()))
        self.pin = self.root / "trusted.sha256"
        self.enterContext(patch.object(runtime, "PIN", self.pin))
        self.payload = b"revision-specific physics driver\n"
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.make_bundle()

    def make_bundle(self, *, filename="scripts/physics_replay.py", contents=None):
        record = {"tasks": self.tasks, "files": {filename: [self.digest, 0o755]}}
        with ZipFile(self.bundle, "w") as archive:
            archive.writestr("index.json", json.dumps({"format": 1, "revisions": {self.commit: record}}))
            archive.writestr("objects/" + self.digest, self.payload if contents is None else contents)
        self.pin.write_text(hashlib.sha256(self.bundle.read_bytes()).hexdigest())

    def extract(self):
        return runtime.materialize(self.bundle, self.commit, self.cache)

    def test_parallel_extract_and_cache_reuse(self):
        with ThreadPoolExecutor(2) as pool:
            first, second = [job.result() for job in (pool.submit(self.extract), pool.submit(self.extract))]
        self.assertEqual(first, second)
        driver = first / "scripts/physics_replay.py"
        self.assertEqual(driver.read_bytes(), self.payload)
        self.assertEqual(driver.stat().st_mode & 0o777, 0o555)

    def test_two_concurrent_collector_revisions_share_verified_bytes(self):
        revisions = dict(list(runtime.SUPPORTED_REVISIONS.items())[:2])
        name = "scripts/physics_replay.py"
        index = {commit: {"tasks": tasks, "files": {name: [self.digest, 0o755]}}
                 for commit, tasks in revisions.items()}
        with ZipFile(self.bundle, "w") as archive:
            archive.writestr("index.json", json.dumps({"format": 1, "revisions": index}))
            archive.writestr("objects/" + self.digest, self.payload)
        self.pin.write_text(hashlib.sha256(self.bundle.read_bytes()).hexdigest())
        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(lambda rev: runtime.materialize(self.bundle, rev, self.cache), revisions)
        self.assertTrue((first / name).samefile(second / name))
        self.assertEqual((first / name).stat().st_mode & 0o222, 0)

    def test_modified_zip_is_rejected_before_cache_reuse(self):
        self.extract()
        with self.bundle.open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.extract()

    def test_modified_or_unlisted_python_is_rejected(self):
        root = self.extract()
        extra = root / "sitecustomize.py"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "Unexpected file"):
            self.extract()
        extra.unlink()
        driver = root / "scripts/physics_replay.py"
        driver.chmod(0o755)
        driver.write_text("mutated")
        with self.assertRaisesRegex(ValueError, "Modified physics cache"):
            self.extract()

    def test_incomplete_objects_and_traversal_leave_no_snapshot(self):
        for name, contents, message in (
            ("safe.py", b"bad bytes", "content mismatch"),
            ("../invalid.py", self.payload, "Invalid physics runtime path"),
        ):
            with self.subTest(name=name):
                self.make_bundle(filename=name, contents=contents)
                with self.assertRaisesRegex(ValueError, message):
                    self.extract()
                self.assertFalse((self.cache / self.pin.read_text() / self.commit).exists())


if __name__ == "__main__":
    unittest.main()
