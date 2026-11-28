"""Reject unusable judgments before scoring and recover failed cached requests."""

import json
from pathlib import Path
import tempfile
import unittest

from c3edit_agent.validation import verify_result
from test_pipeline import MockClient
from test_robustness import TransportClient, configuration, run


class VerifierRecovery(unittest.TestCase):
    def test_valid_results_are_returned_unchanged(self):
        value = {'results': [{'id': '1.1', 'answer': 'Yes', 'evidence': 'visible'}]}
        self.assertIs(verify_result(value), value)

    def test_invalid_fields_and_duplicate_ids_are_rejected(self):
        invalid = [
            {'\nid': '1.1', 'answer': 'Yes'},
            {'id': '1.1', 'answer\n': 'Yes'},
            {'id': '1.\n1', 'answer': 'Yes'},
            {'id': '1.1 ', 'answer': 'Yes'},
            {'id': '1.1', 'answer': '\nYes'},
            {'id': None, 'answer': 'Yes'},
        ]
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                verify_result({'results': [row]})
        with self.assertRaisesRegex(ValueError, 'duplicate_check_id'):
            verify_result({'results': [{'id': '1.1', 'answer': 'Yes'}] * 2})

    def test_invalid_response_retries_with_a_new_request(self):
        with tempfile.TemporaryDirectory() as directory:
            config = configuration(directory)
            requests = []

            def respond(role, payload):
                requests.append(payload)
                if len(requests) == 1:
                    return '{"results":[{"\nid":"1.1","answer":"Yes"}]}'
                return '{"results":[{"id":"1.1","answer":"Yes"}]}'

            client = TransportClient(config, respond)
            events = []
            client.emit = events.append
            result = client.call('base_verifier', 'Check the cube.', [], verify_result)
            self.assertEqual(len(requests), 2)
            self.assertEqual([e['status'] for e in events], ['parse_error', 'ok'])
            self.assertTrue(events[0]['parsed_lenient'])
            self.assertEqual(result['results'][0]['id'], '1.1')

    def test_resume_rejects_failure_and_invalid_success_caches(self):
        for cached in (
            {'__parse_failure__': 'invalid JSON'},
            {'results': [{'\nid': '1.1', 'answer': 'Yes'}]},
            {'results': [{'id': '1.1', 'answer': 'Yes'}] * 2},
        ):
            with self.subTest(cached=cached), tempfile.TemporaryDirectory() as directory:
                backend = MockClient()
                pipeline, final, _ = run(directory, backend)
                cache = next(
                    p for p in (final.parent / 'cache').glob('*.json')
                    if json.loads(p.read_text())['signature']['role'] == 'base_verifier'
                )
                entry = json.loads(cache.read_text())
                entry['value'] = cached
                cache.write_text(json.dumps(entry))
                backend.calls.clear()

                def no_generation(*args, **kwargs):
                    raise AssertionError('Existing generated images must be reused')

                pipeline.editor.generate = no_generation
                pipeline.run(Path(directory) / 'source.png', 'Make the cube red.', 2)
                self.assertEqual(backend.calls, ['base_verifier'])
                self.assertNotIn('__parse_failure__', json.loads(cache.read_text())['value'])


if __name__ == '__main__':
    unittest.main()
