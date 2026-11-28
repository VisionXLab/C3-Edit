import unittest
import yaml
import numpy as np
from c3edit_agent.selection import choose
from c3edit_agent.repair import target_for, accept
from c3edit_agent.candidates.multi_step_decomposition import retry_needed, retained, writeback_mode
from c3edit_agent.compositing import feather_composite, repair_composite
from c3edit_agent.validation import guard_result
from c3edit_agent.llm_client import Client
import json
from pathlib import Path


class Decisions(unittest.TestCase):

    def test_successful_comparison_survives_all_negative_scores(self):
        result = choose({'direct_0': -1, 'direct_1': -1}, {'status': 'ok', 'chosen': 'direct_1'})
        self.assertEqual(result['chosen_candidate'], 'direct_1')

    def test_literal_no_retry_and_ties(self):
        self.assertFalse(retry_needed([{'id': '1.1'}], 0))
        self.assertTrue(retry_needed([{'answer': 'No'}], 1))
        self.assertFalse(retry_needed([{'answer': 'No'}], 2))
        self.assertEqual(retained(0.5, 0.5), 'first')

    def test_fixed_second_target_is_not_replaced(self):
        plan = {'edits': [{'id': i, 'scope': 'local', 'checks': ['q']} for i in (1, 2, 3)]}
        initial = {f'{i}.1': 'No' for i in (1, 2, 3)}
        current = {**initial, '2.1': 'Yes'}
        self.assertIsNone(target_for(plan, initial, current, 2))

    def test_preservation_only_vetoes_significant_regression(self):
        plan = {'edits': [{'id': 1, 'checks': ['a', 'b']}]}
        before = {'1.1': 'Yes', '1.2': 'No'}
        after = {'1.1': 'Yes', '1.2': 'Yes'}
        pq = [{'qid': 'p1', 'severity': 'significant'}]
        gb = {'status': 'ok', 'results': [{'qid': 'p1', 'answer': 'Yes'}]}
        ga = {'status': 'ok', 'results': [{'qid': 'p1', 'answer': 'No'}]}
        self.assertEqual(accept(plan, before, after, pq, gb, ga)['reason'], 'rejected_preservation')
        self.assertTrue(accept(plan, before, after, pq, gb, {'status': 'parse_failed'})['accepted'])
        self.assertEqual(
            guard_result(
                {'results': [{'qid': 'p1', 'answer': 'No', 'change': ' '}]},
                pq
            )['results'][0]['answer'],
            'Yes'
        )

    def test_mask_boundary_and_feather_support_are_distinct(self):
        s = np.zeros((200, 200, 3), dtype='uint8')
        g = np.full_like(s, 255)
        m = np.zeros((200, 200), bool)
        m[60:140, 60:140] = True
        feather = feather_composite(s, g, m)[0]
        clipped = repair_composite(s, g, m)[0]
        self.assertTrue(np.any(feather != clipped))
        c = {'status': 'ok', 'edits': [{'category': 'ATTRIBUTE'}]}
        boundary = np.zeros((10, 10), bool)
        boundary[:9] = True
        self.assertEqual(writeback_mode('local', c, boundary), 'local')
        boundary[9, 0] = True
        self.assertEqual(writeback_mode('local', c, boundary), 'mask_global')

    def test_low_or_missing_reasoning_is_recorded_without_stopping(self):
        client = Client({})
        client.observe('verify', {'completion_tokens_details': {'reasoning_tokens': 0}})
        client.observe('verify', {'completion_tokens_details': {'reasoning_tokens': 121}})
        client.observe('verify', None)
        totals = client.finish_batch()['verify']
        self.assertEqual(totals['reasoning'], [0, 121])
        self.assertEqual(totals['missing'], 1)

    def test_payload_uses_default_reasoning_and_role_temperature_retry(self):
        config = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / 'configs/default.yaml').read_text()
        )
        calls = []

        def transport(endpoint, key, payload, timeout):
            calls.append(payload)
            return {
                'usage': {'completion_tokens_details': {'reasoning_tokens': 121}},
                'choices': [
                    {
                        'finish_reason': 'stop',
                        'message': {'content': 'bad' if len(calls) == 1 else '{"ok":true}'}
                    }
                ]
            }
        client = Client(config, transport=transport)
        value = client.call(
            'base_verifier',
            'test',
            [np.zeros((8, 8, 3), dtype='uint8')],
            lambda d: d
        )
        self.assertTrue(value['ok'])
        self.assertEqual(client.finish_batch()['base_verifier']['reasoning'], [121, 121])
        self.assertEqual([c['temperature'] for c in calls], [0, 0.3])
        self.assertTrue(
            all(
                (
                    not any(
                        (k in c for k in ('reasoning', 'reasoning_effort', 'thinking', 'seed'))
                    ) for c in calls
                )
            )
        )
if __name__ == '__main__':
    unittest.main()
