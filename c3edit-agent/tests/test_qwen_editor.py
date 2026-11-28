from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from c3edit_agent.backends import QwenEditorPool
from c3edit_agent.runner import load_pipeline


class QwenPoolTest(unittest.TestCase):
    def test_parallel_requests_keep_seed_input_and_device_exclusive(self):
        pool = QwenEditorPool({'devices': ['cuda:0', 'cuda:1'], 'target_pixels': 1024})
        lock = threading.Lock()
        active = set()
        peak = []
        def render(device, condition, prompt, seed):
            with lock:
                self.assertNotIn(device, active)
                active.add(device)
                peak.append(len(active))
            try:
                time.sleep(0.02)
                self.assertIn(f'Instruction: request {seed}', prompt)
                self.assertEqual(int(np.asarray(condition)[0, 0, 0]), seed)
                return np.full((32, 32, 3), seed, np.uint8), {'device': device}
            finally:
                with lock:
                    active.remove(device)
        with tempfile.TemporaryDirectory() as d, patch.object(pool, '_render', render):
            def run(seed):
                result, info = pool.generate(np.full((32,32,3), seed, np.uint8),
                    f'request {seed}', seed, Path(d) / f'{seed}.png')
                self.assertTrue(np.all(result == seed))
                self.assertEqual(info['seed'], seed)
            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(run, range(8)))
        self.assertEqual(max(peak), 2)
        self.assertEqual(pool.available.qsize(), 2)

    def test_failed_render_returns_lease_and_can_resume(self):
        pool = QwenEditorPool({'devices': ['cuda:0'], 'target_pixels': 1024})
        with tempfile.TemporaryDirectory() as d:
            with patch.object(pool, '_render', side_effect=RuntimeError('failed')):
                with self.assertRaises(RuntimeError):
                    pool.generate(np.zeros((32,32,3), np.uint8), 'edit', 1, Path(d)/'x.png')
            self.assertEqual(pool.available.qsize(), 1)
            with patch.object(pool, '_render', return_value=(np.zeros((32,32,3), np.uint8), {})):
                pool.generate(np.zeros((32,32,3), np.uint8), 'edit', 1, Path(d)/'x.png')

    def test_config_load_is_lazy_and_method_parameters_match(self):
        root = Path(__file__).resolve().parents[1]
        pipeline = load_pipeline(root/'configs/default.yaml')
        self.assertIsInstance(pipeline.editor, QwenEditorPool)
        self.assertEqual(pipeline.editor.pipelines, {})
        previous = yaml.safe_load((root/'configs/api_editor.yaml').read_text())
        previous['sam']['checkpoint'] = str(root / 'configs' / previous['sam']['checkpoint'])
        for key in ('api', 'roles', 'offsets', 'algorithm', 'base_seed', 'seed_stride', 'workers', 'sam'):
            self.assertEqual(pipeline.config[key], previous[key])
        with self.assertRaises(ValueError):
            QwenEditorPool({'devices': ['cuda:0', 'cuda:0']})


if __name__ == '__main__':
    unittest.main()
