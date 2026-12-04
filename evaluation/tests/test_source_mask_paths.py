"""Source-mask manifest path resolution and retry behaviour."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from masks import resolve_asset_path, source_mask_from_asset  # noqa: E402
from prepare_source_masks import asset_is_complete  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


class SourceMaskPathTests(unittest.TestCase):
    def test_manifest_relative_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "configs"
            masks_dir = Path(tmp) / "data" / "source_masks"
            root.mkdir()
            masks_dir.mkdir(parents=True)
            mask = np.zeros((4, 6), dtype=np.uint8)
            mask[1:3, 2:4] = 255
            Image.fromarray(mask).save(masks_dir / "001_source_mask.png")
            asset = {"id": 1, "status": "ok", "mask_path": "001_source_mask.png"}
            loaded = source_mask_from_asset(
                asset, root=root, masks_dir=masks_dir, height=4, width=6
            )
            self.assertEqual(int(loaded.sum()), 4)

    def test_config_relative_path_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "configs"
            masks_dir = Path(tmp) / "masks"
            root.mkdir()
            masks_dir.mkdir()
            (root / "mask.png").write_bytes(b"x")
            self.assertEqual(
                resolve_asset_path("mask.png", masks_dir, root), root / "mask.png"
            )

    def test_bundled_demo_manifest_resolves(self):
        masks_dir = REPO / "data" / "demo" / "source_masks"
        root = REPO / "evaluation" / "configs"
        rows = [
            json.loads(line)
            for line in (masks_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(rows)
        for row in rows:
            self.assertTrue(resolve_asset_path(row["mask_path"], masks_dir, root).exists())

    def test_grounding_errors_are_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "m.png").write_bytes(b"x")
            self.assertFalse(asset_is_complete({"status": "grounding_error"}, root, "case"))
            self.assertTrue(
                asset_is_complete({"status": "ok", "mask_path": "m.png"}, root, "case")
            )
            self.assertFalse(
                asset_is_complete({"status": "grounding_error"}, root, "atomic")
            )


if __name__ == "__main__":
    unittest.main()
