"""Public-file reuse and verified reconstruction of the Newton/Wuji2 physics bundle."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from build_physics_runtime import put
import pack_physics_supplement as packer
from prepare_physics_bundle import prepare


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.delivery = self.root / "delivery"
        self.original = self.root / "canonical.zip"
        self.result = self.root / "rebuilt.zip"
        self.pin = self.root / "pin"
        shared = b"public asset"
        unique = b"historical asset"
        self.name = "asset.bin"
        (self.root / self.name).write_bytes(shared)
        shared_id = hashlib.sha256(shared).hexdigest()
        unique_id = hashlib.sha256(unique).hexdigest()
        with ZipFile(self.original, "w") as bundle:
            put(bundle, "objects/" + shared_id, shared)
            put(bundle, "objects/" + unique_id, unique)
            put(bundle, "index.json", b'{"format":1}')
        self.pin.write_text(hashlib.sha256(self.original.read_bytes()).hexdigest())
        blob = hashlib.sha1(b"blob 12\0" + shared).hexdigest()
        tree = {self.name: (0o644, blob)}
        with patch.object(packer, "git", return_value=b"a" * 40), patch.object(packer, "git_tree", return_value=tree):
            packer.pack(self.original, "HEAD", self.delivery, root=self.root)

    def test_contribution_reuses_public_bytes_and_rebuilds_exactly(self):
        recipe = json.loads((self.delivery / "recipe.json").read_text())
        shared_id, public_path = recipe["objects"][0]
        self.assertEqual(public_path, self.name)
        with ZipFile(self.delivery / "supplement.zip") as extra:
            self.assertNotIn("objects/" + shared_id, extra.namelist())
        prepare(self.result, root=self.root, delivery=self.delivery, pin=self.pin)
        self.assertEqual(self.result.read_bytes(), self.original.read_bytes())

    def test_bad_output_checksum_preserves_existing_destination(self):
        self.pin.write_text("f" * 64)
        self.result.write_bytes(b"old release")
        with self.assertRaisesRegex(ValueError, "does not match"):
            prepare(self.result, root=self.root, delivery=self.delivery, pin=self.pin)
        self.assertEqual(self.result.read_bytes(), b"old release")

    def test_missing_checkout_asset_explains_how_to_recover(self):
        (self.root / self.name).unlink()
        with self.assertRaisesRegex(ValueError, "full HandsOn checkout"):
            prepare(self.result, root=self.root, delivery=self.delivery, pin=self.pin)
        self.assertFalse(self.result.exists())
