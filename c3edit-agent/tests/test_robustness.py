"""Offline regression tests for parsing, planning recovery and explicit degradation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from c3edit_agent import planning
from c3edit_agent.llm_client import Client, ParseFailure, PendingCase, extract
from c3edit_agent.pipeline import Pipeline
from c3edit_agent.health import counts as health_counts
from c3edit_agent.utils import rgb, save
from test_pipeline import MockClient, MockEditor, NoSegmenter

ROOT = Path(__file__).resolve().parents[1]


def configuration(directory):
    config = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
    config['output_dir'] = str(directory)
    for settings in config['roles'].values():
        settings['backoff'] = 0
    return config


def prompts():
    return {p.stem: p.read_text() for p in (ROOT / 'prompts').glob('*.txt')}


def run(directory, client, case_id=2, config=None):
    config = config or configuration(directory)
    pipeline = Pipeline(config, prompts(), client, MockEditor(), NoSegmenter())
    source = Path(directory) / 'source.png'
    save(source, np.zeros((32, 32, 3), dtype='uint8'))
    final = pipeline.run(source, 'Make the cube red.', case_id)
    return pipeline, final, json.loads((final.parent / 'trajectory.json').read_text())


class TransportClient(Client):
    def __init__(self, config, responder):
        self.responder = responder
        super().__init__(config, transport=self.respond)

    def call(self, role, *args, **kwargs):
        self.role = role
        return super().call(role, *args, **kwargs)

    def respond(self, endpoint, key, payload, timeout):
        content = self.responder(self.role, payload)
        return {'usage': {'completion_tokens_details': {'reasoning_tokens': 0}},
                'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]}


class RobustParsing(unittest.TestCase):
    def test_control_characters_retry_once_without_repairing_other_json_errors(self):
        original = json.loads
        with patch('c3edit_agent.llm_client.json.loads', wraps=original) as loads:
            info = {}
            self.assertEqual(extract('{"text":"first\nsecond"}', info),
                             {'text': 'first\nsecond'})
            self.assertEqual(loads.call_count, 2)
            self.assertTrue(info['parsed_lenient'])
            self.assertEqual(loads.call_args.kwargs, {'strict': False})
        with patch('c3edit_agent.llm_client.json.loads', wraps=original) as loads:
            with self.assertRaises(json.JSONDecodeError):
                extract('{"text": bad}')
            self.assertEqual(loads.call_count, 1)
        with self.assertRaises(ValueError):
            extract('[1, 2, 3]')

    def test_lenient_parse_is_in_request_and_trajectory_health(self):
        with tempfile.TemporaryDirectory() as directory:
            config = configuration(directory)
            backend = MockClient()
            def respond(role, payload):
                data = backend.call(role, '', [], lambda value: value)
                if role == 'preservation_questions':
                    data['questions'][0]['q'] = 'Is detail 0\nunchanged?'
                text = json.dumps(data)
                return text.replace('\\n', '\n') if role == 'preservation_questions' else text
            _, _, trace = run(directory, TransportClient(config, respond), config=config)
            self.assertTrue(trace['health']['parsed_lenient'])
            self.assertTrue(any(e.get('parsed_lenient') for e in trace['api_calls']))
            self.assertTrue(trace['health']['planning']['preservation_questions']['valid'])
            self.assertTrue(trace['health']['final_generated'])
            self.assertFalse(trace['health']['degraded'])

    def test_pending_request_keeps_api_error_and_unresolved_planner_health(self):
        with tempfile.TemporaryDirectory() as directory:
            config = configuration(directory)
            config['roles']['decompose']['attempts'] = 1
            def unavailable(role, payload):
                raise TimeoutError('offline test')
            pipeline = Pipeline(config, prompts(), TransportClient(config, unavailable),
                                MockEditor(), NoSegmenter())
            source = Path(directory) / 'source.png'
            save(source, np.zeros((32, 32, 3), dtype='uint8'))
            with self.assertRaises(PendingCase):
                pipeline.run(source, 'Make the cube red.', 2)
            trace = json.loads((Path(directory) / '2/trajectory.pending.json').read_text())
            self.assertEqual(trace['health']['api']['transport_error_attempts'], 1)
            self.assertEqual(trace['health']['planning']['decompose']['status'], 'transport_error')
            self.assertIsNone(trace['health']['planning']['decompose']['valid'])
            self.assertFalse(trace['health']['final_generated'])


class RobustPlanning(unittest.TestCase):
    def test_second_joint_attempt_is_real_and_combined_success_resumes_from_cache(self):
        class SplitPlanner(MockClient):
            count = 0
            def call(self, role, *args):
                value = super().call(role, *args)
                if role == 'multi_step_plan':
                    self.count += 1
                    value['steps' if self.count == 1 else 'preservation_questions'] = []
                return value
        with tempfile.TemporaryDirectory() as directory:
            backend = SplitPlanner()
            pipeline, final, trace = run(directory, backend)
            self.assertEqual(backend.count, 2)
            self.assertFalse(trace['multi_step_plan_failed'])
            self.assertEqual(len(trace['planning']['preservation_questions']), 3)
            records = [j for j in trace['judgments'] if j['role'] == 'multi_step_plan']
            self.assertEqual(len(records), 2)
            self.assertEqual(records[-1]['logical_attempt'], 1)
            count = len(backend.calls)
            pipeline.run(Path(directory) / 'source.png', 'Make the cube red.', 2)
            self.assertEqual(len(backend.calls), count)
            resumed = json.loads((final.parent / 'trajectory.json').read_text())
            self.assertEqual(resumed['planning']['preservation_questions'],
                             trace['planning']['preservation_questions'])

    def test_parse_failure_on_first_joint_attempt_does_not_poison_second(self):
        class FailOnce(MockClient):
            count = 0
            def call(self, role, *args):
                if role == 'multi_step_plan':
                    self.count += 1
                    if self.count == 1:
                        self.calls.append(role)
                        raise ParseFailure('invalid response')
                return super().call(role, *args)
        with tempfile.TemporaryDirectory() as directory:
            backend = FailOnce()
            _, _, trace = run(directory, backend)
            self.assertEqual(backend.count, 2)
            self.assertFalse(trace['multi_step_plan_failed'])
            self.assertTrue(trace['health']['planning']['multi_step_plan']['valid'])

    def test_joint_failure_disables_both_joint_candidates_even_with_a_valid_half(self):
        class PartialOnly(MockClient):
            def call(self, role, *args):
                value = super().call(role, *args)
                if role == 'multi_step_plan':
                    value['steps'] = []
                return value
        with tempfile.TemporaryDirectory() as directory:
            backend = PartialOnly()
            _, _, trace = run(directory, backend)
            self.assertEqual(backend.calls.count('multi_step_plan'), 2)
            self.assertTrue(trace['multi_step_plan_failed'])
            self.assertFalse(trace['plan_failed'])
            self.assertIsNotNone(trace['planning']['preservation_questions'])
            names = {g['name'] for g in trace['generations']}
            self.assertNotIn('instruction_enhancement_preserve', names)
            self.assertFalse(any(name.startswith('step') for name in names))
            self.assertNotIn('preservation', backend.calls)
            self.assertTrue(trace['health']['degraded'])

    def test_invalid_decomposition_generates_only_two_direct_candidates(self):
        class FailedDecomposition(MockClient):
            def call(self, role, *args):
                if role == 'decompose':
                    self.calls.append(role)
                    raise ParseFailure('invalid decomposition')
                if role == 'compare':
                    self.calls.append(role)
                    return args[-1]({'winner': 'B'})
                raise AssertionError('No other role may run after decomposition failure')
        with tempfile.TemporaryDirectory() as directory:
            backend = FailedDecomposition()
            _, final, trace = run(directory, backend)
            self.assertEqual(backend.calls, ['decompose'] * 3 + ['compare'])
            self.assertEqual([g['name'] for g in trace['generations']], ['direct_0', 'direct_1'])
            self.assertTrue(trace['plan_failed'])
            self.assertFalse(trace['multi_step_plan_failed'])
            self.assertEqual(trace['degraded_selection']['chosen_candidate'], 'direct_1')
            self.assertEqual(trace['anchor']['mode'], 'planner_invalid')
            self.assertEqual(trace['anchor']['mask_area'], 0.0)
            self.assertEqual(trace['refocus']['status'], 'skipped_plan_failed')
            self.assertNotIn('scores', trace['exploration_selection'])
            self.assertEqual(final.read_bytes(),
                             (final.parent / 'candidates/direct_1.png').read_bytes())
            self.assertTrue(trace['health']['final_generated'])

    def test_decomposition_has_at_most_two_extra_physical_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            config = configuration(directory)
            calls = []
            def respond(role, payload):
                calls.append((role, payload['temperature']))
                return 'invalid JSON' if role == 'decompose' else '{"winner":"A"}'
            _, _, trace = run(directory, TransportClient(config, respond), config=config)
            self.assertEqual([t for role, t in calls if role == 'decompose'], [0, 0.3, 0, 0])
            self.assertTrue(trace['plan_failed'])
            self.assertEqual(trace['health']['api']['parse_error_attempts'], 4)
            self.assertTrue(trace['health']['api']['any_success'])
            self.assertFalse(trace['health']['api']['all_attempts_succeeded'])

    def test_comparison_unavailable_in_direct_fallback_still_outputs_an_explicit_fallback(self):
        class FailedEverything(MockClient):
            def call(self, role, *args):
                self.calls.append(role)
                if role == 'compare':
                    raise PendingCase('mock transport failure')
                raise ParseFailure('invalid plan')
        with tempfile.TemporaryDirectory() as directory:
            _, _, trace = run(directory, FailedEverything())
            self.assertTrue(trace['health']['final_generated'])
            self.assertEqual(trace['degraded_selection']['chosen_candidate'], 'direct_0')
            self.assertEqual(trace['degraded_selection']['comparison']['status'], 'failed')
            self.assertIn('direct_comparison_unavailable',
                          trace['health']['degradation_reasons'])

    def test_failed_planning_cache_is_ignored_and_success_cache_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            config = configuration(directory)
            backend = MockClient()
            pipeline = Pipeline(config, prompts(), backend, MockEditor(), NoSegmenter())
            folder = Path(directory) / '2'
            from c3edit_agent.cache import Cache
            cache = Cache(folder / 'cache')
            source = np.zeros((32, 32, 3), dtype='uint8')
            prompt = prompts()['decompose'].replace('{final_instruction}', 'Make the cube red.')
            cache.put(pipeline._signature('decompose', prompt, [source]),
                      {'__parse_failure__': 'old terminal planning failure'})
            image = Path(directory) / 'source.png'
            save(image, source)
            pipeline.run(image, 'Make the cube red.', 2)
            self.assertEqual(backend.calls.count('decompose'), 1)
            next_backend = MockClient()
            resumed = Pipeline(config, prompts(), next_backend, MockEditor(), NoSegmenter())
            resumed.run(image, 'Make the cube red.', 2)
            self.assertEqual(next_backend.calls, [])

    def test_process_resume_retries_failed_planning_without_reissuing_successful_plans(self):
        class MissingEarly(MockClient):
            def call(self, role, *args):
                if role == 'preservation_questions':
                    self.calls.append(role)
                    raise ParseFailure('failed early questions')
                return super().call(role, *args)
        with tempfile.TemporaryDirectory() as directory:
            _, _, before = run(directory, MissingEarly())
            self.assertFalse(before['health']['planning']['preservation_questions']['valid'])
            backend = MockClient()
            _, _, after = run(directory, backend)
            self.assertIn('preservation_questions', backend.calls)
            self.assertNotIn('decompose', backend.calls)
            self.assertNotIn('multi_step_plan', backend.calls)
            self.assertTrue(after['health']['planning']['preservation_questions']['valid'])
            self.assertFalse(after['health']['degraded'])

    def test_decomposition_recovers_on_additional_request_and_promotes_success(self):
        class Recovering(MockClient):
            count = 0
            def call(self, role, *args):
                if role == 'decompose':
                    self.count += 1
                    if self.count == 1:
                        self.calls.append(role)
                        raise ParseFailure('first invalid')
                return super().call(role, *args)
        with tempfile.TemporaryDirectory() as directory:
            backend = Recovering()
            pipeline, _, trace = run(directory, backend)
            self.assertFalse(trace['plan_failed'])
            self.assertEqual(backend.count, 2)
            self.assertEqual(trace['health']['planning']['decompose']['logical_attempts'], 2)
            pipeline.run(Path(directory) / 'source.png', 'Make the cube red.', 2)
            self.assertEqual(backend.count, 2)

    def test_health_aggregate_keeps_degraded_final_images(self):
        class Invalid(MockClient):
            def call(self, role, *args):
                if role == 'decompose':
                    raise ParseFailure('invalid')
                return super().call(role, *args)
        with tempfile.TemporaryDirectory() as directory:
            _, _, normal = run(Path(directory) / 'normal', MockClient())
            _, _, degraded = run(Path(directory) / 'degraded', Invalid())
            summary = health_counts([normal, degraded])
            self.assertEqual(summary['cases'], 2)
            self.assertEqual(summary['final_generated'], 2)
            self.assertEqual(summary['plan_failed'], 1)
            self.assertEqual(summary['degraded'], 1)
            self.assertEqual(summary['planning']['decompose']['valid'], 1)
            self.assertEqual(summary['planning']['decompose']['invalid'], 1)


if __name__ == '__main__':
    unittest.main()
