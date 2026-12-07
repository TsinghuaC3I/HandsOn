"""Release scope regressions for the collector snapshot exporter."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import build_physics_runtime as builder


class SourceScopeTests(unittest.TestCase):
    def test_collects_task_imports_and_recorded_fingerprint_files(self):
        prefix = "dexjoco/dexjoco/"
        common = prefix + "sim/isaaclab/abc_collection_env.py"
        task = prefix + "tasks/a01_fruit_to_bucket/config.py"
        fingerprint = "scripts/record_demos_zarr.py"
        other_task = prefix + "tasks/other/config.py"
        unrelated = prefix + "sim/isaaclab/unrelated_project.py"
        init = prefix + "tasks/__init__.py"
        files = {common, task, fingerprint, other_task, unrelated, init}
        modules = {
            "shared": [common.removeprefix(prefix)],
            builder.A01: [task.removeprefix(prefix)],
            builder.C05: [other_task.removeprefix(prefix)],
        }
        identity = f"_B03_PHYSICS_SOURCE_PATHS = ({fingerprint!r},)"
        with patch.object(builder, "git", return_value=identity.encode()):
            selected = builder.runtime_sources(None, "revision", files, [builder.A01], modules)
        self.assertEqual(selected, {common, task, fingerprint, init})
        self.assertFalse(builder.select(unrelated, [builder.A01]))
        self.assertFalse(builder.select(other_task, [builder.A01]))

    def test_allowlist_only_names_python_sources(self):
        modules = json.loads(Path(builder.__file__).with_name("physics_runtime_modules.json").read_text())
        self.assertEqual(set(modules), {"shared", builder.A01, builder.B03, builder.C05})
        for names in modules.values():
            self.assertEqual(names, sorted(set(names)))
            for name in names:
                self.assertFalse(Path(name).is_absolute())
                self.assertNotIn("..", Path(name).parts)
                self.assertTrue(name.endswith(".py"))


if __name__ == "__main__":
    unittest.main()
