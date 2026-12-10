"""Unit tests for the Vulkan TLAS 32-instance-block deterministic sort layer."""
import json
import os
from pathlib import Path
import random
import re
import tempfile
import unittest

from handson.evaluation import tlas_sort


def _uvec2_insertion_sort(values: list[int], desc: bool) -> list[int]:
    """Exact Python mirror of the SPIR-V 1.0 uvec2 comparator in tlas_sort_layer.c."""
    arr = [(v & 0xFFFFFFFF, (v >> 32) & 0xFFFFFFFF) for v in values]
    for i in range(1, len(arr)):
        key = arr[i]
        j = i
        while j > 0:
            prev = arr[j - 1]
            p_lo, p_hi = prev
            k_lo, k_hi = key
            is_gt = (p_hi > k_hi) or (p_hi == k_hi and p_lo > k_lo)
            is_lt = (p_hi < k_hi) or (p_hi == k_hi and p_lo < k_lo)
            swap = is_lt if desc else is_gt
            if not swap:
                break
            arr[j] = prev
            j -= 1
        arr[j] = key
    return [(hi << 32) | lo for lo, hi in arr]


class TlasSortLayerTests(unittest.TestCase):
    def test_spirv_header_and_embedded_c_array_match(self):
        words = tlas_sort.make_sort_spirv()
        self.assertEqual(words[0], 0x07230203)  # SPIR-V magic
        self.assertEqual(words[1], 0x00010000)  # SPIR-V 1.0
        self.assertGreater(words[3], 10)  # ID bound

        c_src = tlas_sort.LAYER_SOURCE.read_text()
        m = re.search(r"static const uint32_t sort_spirv\[\]\s*=\s*\{([^}]+)\};", c_src)
        self.assertIsNotNone(m, "sort_spirv[] not found in tlas_sort_layer.c")
        embedded = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
        self.assertEqual(embedded, words)

    def test_uvec2_sort_recovers_canonical_order_after_32_instance_block_scrambling(self):
        rng = random.Random(2056710361)
        base = 0x00007F00_FFFFF000  # crosses 32-bit boundary to test hi/lo compare
        canonical = [base + i * 64 for i in range(185)]
        blocks = [canonical[i : i + 32] for i in range(0, len(canonical), 32)]
        for _ in range(25):
            perm = list(blocks)
            rng.shuffle(perm)
            scrambled = [ptr for blk in perm for ptr in blk]
            self.assertEqual(_uvec2_insertion_sort(scrambled, desc=False), canonical)
            self.assertEqual(_uvec2_insertion_sort(scrambled, desc=True), list(reversed(canonical)))

    def test_manifest_and_activate_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = root / "libhandson_tlas_sort.so"
            lib.write_bytes(b"stub")
            data_root = root / "vk-data"
            log = root / "tlas.log"

            base_env = {"VK_ADD_LAYER_PATH": "/existing/layers", "XDG_DATA_DIRS": "/usr/share"}
            env = tlas_sort.activate_env(
                base_env,
                library_path=lib,
                data_root=data_root,
                mode="asc",
                log_path=log,
            )
            explicit_path = data_root / "vulkan" / "explicit_layer.d" / f"{tlas_sort.LAYER_NAME}.json"
            implicit_path = data_root / "vulkan" / "implicit_layer.d" / f"{tlas_sort.LAYER_NAME}.json"
            self.assertTrue(explicit_path.is_file())
            self.assertTrue(implicit_path.is_file())
            implicit = json.loads(implicit_path.read_text())
            self.assertEqual(implicit["layer"]["name"], tlas_sort.LAYER_NAME)
            self.assertEqual(implicit["layer"]["library_path"], str(lib.resolve()))
            self.assertEqual(implicit["layer"]["enable_environment"], {"VK_TLAS_SORT_ENABLE": "1"})
            self.assertEqual(env["VK_TLAS_SORT_MODE"], "asc")
            self.assertEqual(env["VK_TLAS_SORT_ENABLE"], "1")
            self.assertEqual(env["VK_TLAS_SORT_LOG"], str(log))
            self.assertEqual(
                env["XDG_DATA_DIRS"].split(os.pathsep),
                [str(data_root.resolve()), "/usr/share"],
            )
            self.assertEqual(
                env["VK_ADD_LAYER_PATH"].split(os.pathsep),
                [str(explicit_path.parent.resolve()), "/existing/layers"],
            )
            self.assertEqual(env["VK_LOADER_LAYERS_ENABLE"], tlas_sort.LAYER_NAME)

            off_env = tlas_sort.activate_env(env, library_path=lib, data_root=data_root, mode="off")
            self.assertEqual(off_env["VK_TLAS_SORT_MODE"], "off")
            self.assertEqual(off_env["VK_TLAS_SORT_DISABLE"], "1")
            self.assertNotIn("VK_TLAS_SORT_ENABLE", off_env)

            with self.assertRaises(ValueError):
                tlas_sort.activate_env(base_env, library_path=lib, data_root=data_root, mode="invalid")


if __name__ == "__main__":
    unittest.main()
