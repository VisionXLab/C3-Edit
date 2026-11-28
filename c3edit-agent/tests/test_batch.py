import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
spec = importlib.util.spec_from_file_location(
    'public_batch',
    Path(__file__).resolve().parents[1] / 'scripts/run_batch.py'
)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class BatchStatus(unittest.TestCase):

    def test_failure_keeps_per_case_timing_and_status(self):
        with tempfile.TemporaryDirectory() as directory:

            class Pipeline:
                config = {'output_dir': directory}

                def run(self, *args):
                    raise RuntimeError('test failure')
            row = batch.run_case(Pipeline(), {'id': 0, 'image': 'unused', 'instruction': 'test'})
            self.assertFalse(row['complete'])
            self.assertEqual(row['error_type'], 'RuntimeError')
            self.assertGreaterEqual(row['elapsed_seconds'], 0)
            self.assertEqual(json.loads((Path(directory) / '0/run_status.json').read_text()), row)

    def test_success_keeps_final_path(self):
        with tempfile.TemporaryDirectory() as directory:

            class Pipeline:
                config = {'output_dir': directory}

                def run(self, *args):
                    return Path(directory) / 'final.png'
            row = batch.run_case(Pipeline(), {'id': 0, 'image': 'unused', 'instruction': 'test'})
            self.assertTrue(row['complete'])
            self.assertEqual(row['final_path'], str(Path(directory) / 'final.png'))

    def test_benchmark_json_schema_and_flat_edited_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'images').mkdir()
            (root / 'images/001_easy.jpg').write_bytes(b'src')
            bench_json = root / 'demo.json'
            bench_json.write_text(json.dumps([
                {'id': 1, 'img_path': 'images/001_easy.jpg', 'final_instruction': 'Edit one'},
                {'id': 3, 'img_path': 'images/003_easy.png', 'final_instruction': 'Edit three'},
            ]))
            rows = batch.load_rows(bench_json, ids='1')
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['id'], 1)
            self.assertEqual(rows[0]['image'], str(root / 'images/001_easy.jpg'))
            self.assertEqual(rows[0]['instruction'], 'Edit one')

            out_dir = root / 'out'
            class Pipeline:
                config = {'output_dir': str(out_dir)}
                def run(self, image, instruction, case_id):
                    p = out_dir / str(case_id) / 'final.png'
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b'edited-png')
                    return p

            row = batch.run_case(Pipeline(), rows[0])
            self.assertTrue(row['complete'])
            flat = out_dir / 'edited/001.png'
            self.assertTrue(flat.exists())
            self.assertEqual(flat.read_bytes(), b'edited-png')
            self.assertEqual(row['edited_path'], str(flat))
