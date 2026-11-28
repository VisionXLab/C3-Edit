import json
from pathlib import Path
import sys
import tempfile
import unittest

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


def _load_resolve_source_assets():
    """Load resolve_source_assets without requiring optional image-metric packages."""
    import ast
    from utils import read_jsonl

    src = (PIPELINE_DIR / "run_pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    func_node = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_source_assets"
    )
    ns = {"Path": Path, "Any": object, "read_jsonl": read_jsonl}
    exec(compile(ast.Module(body=[func_node], type_ignores=[]), "run_pipeline.py", "exec"), ns)
    return ns["resolve_source_assets"]


resolve_source_assets = _load_resolve_source_assets()


class SourceMaskFallbackTests(unittest.TestCase):
    def test_falls_back_to_json_source_mask_without_manifest_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            masks_dir = root / "source_masks"
            masks_dir.mkdir()
            mask_file = masks_dir / "001_easy_source_mask.png"
            mask_file.write_bytes(b"mask")
            manifest_path = root / "demo.json"
            records = [
                {
                    "id": 1,
                    "mapping_id": "m1",
                    "source_mask": "source_masks/001_easy_source_mask.png",
                    "force_full_image_mask": False,
                },
                {
                    "id": 1017,
                    "mapping_id": "m1017",
                    "source_mask": "source_masks/1017_extreme_source_mask.png",
                    "force_full_image_mask": True,
                },
            ]
            assets = resolve_source_assets(
                records, manifest_path, masks_dir, masks_dir / "manifest.jsonl"
            )
            self.assertEqual(len(assets), 1)
            self.assertEqual(assets[0]["id"], 1)
            self.assertEqual(Path(assets[0]["mask_path"]).resolve(), mask_file.resolve())

    def test_raises_when_localized_mask_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            masks_dir = root / "source_masks"
            masks_dir.mkdir()
            records = [
                {
                    "id": 2,
                    "mapping_id": "m2",
                    "source_mask": "source_masks/missing.png",
                    "force_full_image_mask": False,
                }
            ]
            with self.assertRaises(FileNotFoundError):
                resolve_source_assets(
                    records, root / "demo.json", masks_dir, masks_dir / "manifest.jsonl"
                )


if __name__ == "__main__":
    unittest.main()
