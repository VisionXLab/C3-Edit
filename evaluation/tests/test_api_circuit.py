"""Offline checks for provider isolation, reset, and bounded 403 retries."""
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import api_limiter as limiter
import judges
import grounding


def forbidden():
    return urllib.error.HTTPError('https://example.invalid/api', 403, 'Forbidden', {}, io.BytesIO(b'blocked'))


class CircuitTests(unittest.TestCase):
    def setUp(self):
        limiter._circuits.clear()

    def test_stops_after_three_and_isolates_endpoint_and_key(self):
        for _ in range(3):
            with self.assertRaises(urllib.error.HTTPError):
                with limiter.provider_request('provider-a', 'key-a'):
                    raise forbidden()
        with self.assertRaises(limiter.ProviderCircuitOpen):
            with limiter.provider_request('provider-a', 'key-a'):
                self.fail('HTTP call should not be reached')
        with limiter.provider_request('provider-b', 'key-a'):
            pass
        with limiter.provider_request('provider-a', 'key-b'):
            pass

    def test_success_resets_counter(self):
        for _ in range(5):
            with self.assertRaises(urllib.error.HTTPError):
                with limiter.provider_request('a', 'k'):
                    raise forbidden()
            with limiter.provider_request('a', 'k'):
                pass

    def test_judge_no_retry_and_no_more_http_after_open(self):
        config = {'model': 'test', 'endpoint': 'provider', 'api_key_env': 'TEST_CIRCUIT_KEY', 'max_retries': 5}
        with patch.dict(os.environ, {'TEST_CIRCUIT_KEY': 'dummy'}), patch.object(judges, '_post_json', side_effect=lambda **kw: (_ for _ in ()).throw(forbidden())) as http:
            for _ in range(3):
                result = judges._call_judge(prompt='test', image_paths=[], config=config, schema_name='test', schema={})
                self.assertEqual(result['attempts'], 1)
            result = judges._call_judge(prompt='test', image_paths=[], config=config, schema_name='test', schema={})
            self.assertEqual(result['attempts'], 0)
            self.assertIn('stopped', result['error'])
            self.assertEqual(http.call_count, 3)

    def test_grounding_uses_same_protection(self):
        config = {'model': 'test', 'endpoint': 'provider', 'api_key_env': 'TEST_CIRCUIT_KEY', 'max_retries': 5}
        with patch.dict(os.environ, {'TEST_CIRCUIT_KEY': 'dummy'}), patch.object(grounding, 'encode_image_data_url', return_value='data:image/png;base64,dummy'), patch.object(grounding, '_http_request', side_effect=lambda **kw: (_ for _ in ()).throw(forbidden())) as http:
            for _ in range(4):
                result = grounding.call_gemini(prompt='test', image_paths=[Path('dummy.png')], config=config)
                self.assertNotEqual(result['call_status'], 'ok')
            self.assertEqual(http.call_count, 3)


if __name__ == '__main__':
    unittest.main()
