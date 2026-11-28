import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml
from c3edit_agent.backends import APIEditor, FluxLocalEditor, QwenEditorPool, create_editor
from c3edit_agent.llm_client import PendingCase
from c3edit_agent.pipeline import Pipeline
from c3edit_agent.runner import load_pipeline
from c3edit_agent.utils import save
from test_pipeline import MockClient, NoSegmenter

ROOT = Path(__file__).resolve().parents[1]


def config():
    return {'backend': 'openai_api', 'endpoint': 'https://example.invalid/images',
            'model': 'qwen/qwen-image-2.1-turbo', 'api_key_env': 'TEST_IMAGE_KEY',
            'target_pixels': 1024, 'resolution': '1K', 'attempts': 1, 'max_concurrency': 1}


def response(size=(32, 32)):
    b = io.BytesIO()
    Image.new('RGB', size, (255, 0, 0)).save(b, 'PNG')
    return {'data': [{'b64_json': base64.b64encode(b.getvalue()).decode()}],
            'usage': {'cost': 0.02}}


class APIEditorTest(unittest.TestCase):
    def test_default_factory_and_api_loader_without_local_weights(self):
        self.assertIsInstance(create_editor({}), QwenEditorPool)
        self.assertIsInstance(create_editor({'backend': 'flux_local'}), FluxLocalEditor)
        with self.assertRaises(ValueError):
            create_editor({'backend': 'typo'})
        with self.assertRaises(ValueError):
            APIEditor({**config(), 'max_concurrency': 0})
        c = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
        c['api']['endpoint'] = 'unused'
        c['sam']['checkpoint'] = 'unused'
        c['editor'] = config()
        c['prompts_dir'] = str(ROOT / 'prompts')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'config.yaml'
            p.write_text(yaml.safe_dump(c))
            self.assertIsInstance(load_pipeline(p).editor, APIEditor)

    def test_payload_uploads_condition_seed_and_wrapper_and_records_cost(self):
        calls = []
        def transport(endpoint, key, payload, timeout):
            calls.append(payload)
            return response()
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / 'result.png'
            output, info = APIEditor(config(), transport).generate(
                np.zeros((32, 32, 3), dtype='uint8'), 'Make the cube red.', 42, dest)
            self.assertEqual(output.shape, (32, 32, 3))
            self.assertEqual(calls[0]['seed'], 42)
            self.assertEqual(calls[0]['n'], 1)
            self.assertIn('Instruction: Make the cube red.', calls[0]['prompt'])
            url = calls[0]['input_references'][0]['image_url']['url']
            self.assertEqual(Image.open(io.BytesIO(base64.b64decode(url.split(',')[1]))).size, (32, 32))
            self.assertEqual(info['api_calls'][0]['usage']['cost'], 0.02)
            self.assertTrue(Path(info['response_path']).exists())

    def test_content_block_logs_status_and_body_without_retry_or_key(self):
        def transport(*args):
            raise urllib.error.HTTPError('url', 400, 'Bad Request', {},
                io.BytesIO(b'{"code":"request_body_blocked","message":"secret-value"}'))
        with tempfile.TemporaryDirectory() as d, patch.dict('os.environ', {'TEST_IMAGE_KEY': 'secret-value'}):
            c = config(); c['attempts'] = 3
            with self.assertRaises(PendingCase) as error:
                APIEditor(c, transport).generate(np.zeros((32, 32, 3), 'uint8'), 'edit', 1, Path(d)/'x.png')
            self.assertEqual(error.exception.details['http_status'], 400)
            ledger = (Path(d)/'x.api.jsonl').read_text()
            self.assertEqual(len(ledger.splitlines()), 1)
            self.assertNotIn('secret-value', ledger)
            self.assertIn('request_body_blocked', ledger)

    def test_transient_retry_keeps_usage_and_prior_failed_attempt(self):
        calls = []
        def transport(*args):
            calls.append(1)
            if len(calls) == 1:
                raise urllib.error.HTTPError('url', 429, 'Rate limit', {}, io.BytesIO(b'busy'))
            return response()
        c = config(); c.update(attempts=2, backoff=0)
        with tempfile.TemporaryDirectory() as d:
            _, info = APIEditor(c, transport).generate(np.zeros((32,32,3),'uint8'), 'edit', 1, Path(d)/'x.png')
            self.assertEqual([e['status'] for e in info['api_calls']], ['http_error','ok'])

    def test_invalid_image_or_aspect_remains_pending_with_raw_evidence(self):
        for data in [{'data': []}, response((64,32)), {'data':[{'b64_json':'invalid'}]}]:
            with tempfile.TemporaryDirectory() as d, self.subTest(data=data):
                dest = Path(d)/'x.png'
                with self.assertRaises(PendingCase):
                    APIEditor(config(), lambda *a: data).generate(np.zeros((32,32,3),'uint8'),'edit',1,dest)
                self.assertFalse(dest.exists())
                self.assertTrue(dest.with_suffix('.api.jsonl').exists())

    def test_full_pipeline_api_backend_resumes_without_regeneration(self):
        c = yaml.safe_load((ROOT/'configs/default.yaml').read_text())
        c['editor'] = config()
        prompts = {p.stem:p.read_text() for p in (ROOT/'prompts').glob('*.txt')}
        calls=[]
        def transport(*args):
            calls.append(args[2]['seed'])
            return response()
        with tempfile.TemporaryDirectory() as d:
            c['output_dir']=d
            source=Path(d)/'source.png';save(source,np.zeros((32,32,3),'uint8'))
            pipeline=Pipeline(c,prompts,MockClient(),APIEditor(config(),transport),NoSegmenter())
            final=pipeline.run(source,'Make the cube red.',2)
            first=list(calls)
            self.assertEqual(len(first),5)
            trace=json.loads((final.parent/'trajectory.json').read_text())
            self.assertTrue(all(g['backend']=='openai_api' for g in trace['generations']))
            pipeline.run(source,'Make the cube red.',2)
            self.assertEqual(calls,first)


if __name__ == '__main__':
    unittest.main()
