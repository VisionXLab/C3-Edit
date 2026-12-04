import yaml
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from c3edit_agent.pipeline import Pipeline
from c3edit_agent.utils import save
from c3edit_agent.llm_client import Client, ParseFailure
ROOT = Path(__file__).resolve().parents[1]


class MockClient:

    def __init__(self):
        self.calls = []

    def call(self, role, prompt, images, validator):
        self.calls.append(role)
        if role == 'decompose':
            data = {
                'edits': [
                    {
                        'id': 1,
                        'source_span': 'Make the cube red.',
                        'explicit_text': 'Make the cube red.',
                        'scope': 'local',
                        'checks': ['Is the cube red?']
                    }
                ]
            }
        elif role == 'preservation_questions':
            data = {
                'questions': [
                    {
                        'q': f'Is detail {i} unchanged?',
                        'entity': 'cube',
                        'risk_type': 'target_unmentioned_part'
                    } for i in range(3)
                ]
            }
        elif role == 'instruction_enhancement_plan':
            data = {'enhanced_edits': ['Make the cube red.'], 'keep_list': ['the cube shape']}
        elif role == 'multi_step_plan':
            data = {
                'preservation_questions': [
                    {
                        'qid': f'p{i}',
                        'edit_id': 1,
                        'severity': 'significant',
                        'question': f'Is detail {i} unchanged?',
                        'keep': f'detail {i}'
                    } for i in range(3)
                ],
                'steps': [{'step': 1, 'kind': 'local', 'edit_ids': [1]}]
            }
        elif role == 'step_classify':
            data = {
                'edits': [
                    {'id': '1', 'category': 'GLOBAL_OTHER', 'target_boxes': [], 'result_boxes': []}
                ]
            }
        elif role == 'compare':
            data = {'winner': 'A'}
        elif role == 'preservation':
            data = {'results': [{'qid': f'p{i}', 'answer': 'Yes', 'change': ''} for i in range(3)]}
        elif role == 'anchor_ground':
            data = {'scope': 'global', 'regions': []}
        else:
            data = {'results': [{'id': '1.1', 'answer': 'Yes'}]}
        return validator(data)


class MockEditor:

    def generate(self, source, instruction, seed, destination):
        output = source.copy()
        output[8:24, 8:24, 0] = 255
        save(destination, output)
        return (output, {'seed': seed, 'instruction': instruction})


class NoSegmenter:

    def segment_operations(self, *args):
        raise AssertionError('Global paths must not segment')


class EmptySegmenter:

    def segment_operations(self, image, operations):
        return {r['operation_idx']: np.zeros(image.shape[:2], bool) for r in operations}


class RepairClient(MockClient):

    def __init__(self, fail=False):
        super().__init__()
        self.fail = fail

    def call(self, role, prompt, images, validator):
        if role == 'base_verifier':
            self.calls.append(role)
            return validator({'results': [{'id': '1.1', 'answer': 'No'}]})
        if role == 'repair_location':
            self.calls.append(role)
            return validator({'status': 'ok', 'boxes': [{'box_2d': [300, 300, 600, 600]}]})
        if role == 'repair_verifier' and self.fail:
            self.calls.append(role)
            raise ParseFailure('exhausted response parsing')
        return super().call(role, prompt, images, validator)


class PipelineTest(unittest.TestCase):

    def test_interrupted_resume_preserves_usage_and_does_not_duplicate_cached_work(self):

        class RecordingClient(Client):

            def __init__(self, config):
                self.responder = MockClient()
                super().__init__(config, transport=self.respond)

            def call(self, role, *args):
                self.role = role
                return super().call(role, *args)

            def respond(self, *args):
                data = self.responder.call(self.role, '', [], lambda d: d)
                return {
                    'usage': {'completion_tokens_details': {'reasoning_tokens': 121}},
                    'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(data)}}]
                }

        class InterruptedEditor(MockEditor):
            count = 0

            def generate(self, *args):
                self.count += 1
                if self.count == 2:
                    raise RuntimeError('simulated interruption')
                return super().generate(*args)
        with tempfile.TemporaryDirectory() as directory:
            config = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
            config['output_dir'] = directory
            prompts = {p.stem: p.read_text() for p in (ROOT / 'prompts').glob('*.txt')}
            pipeline = Pipeline(
                config,
                prompts,
                RecordingClient(config),
                InterruptedEditor(),
                NoSegmenter()
            )
            image = Path(directory) / 'source.png'
            save(image, np.zeros((32, 32, 3), dtype='uint8'))
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                pipeline.run(image, 'Make the cube red.', 2)
            folder = Path(directory) / '2'
            pending = json.loads((folder / 'trajectory.pending.json').read_text())
            self.assertEqual(len(pending['api_calls']), 4)
            pipeline.run(image, 'Make the cube red.', 2)
            complete = json.loads((folder / 'trajectory.json').read_text())
            for key in ('api_calls', 'judgments', 'generation_attempts'):
                self.assertEqual(complete[key][:len(pending[key])], pending[key])
            self.assertEqual(len(complete['generations']), 5)
            self.assertEqual(len(complete['generation_attempts']), 6)
            pipeline.run(image, 'Make the cube red.', 2)
            resumed = json.loads((folder / 'trajectory.json').read_text())
            for key in ('api_calls', 'judgments', 'generation_attempts'):
                self.assertEqual(resumed[key], complete[key])
            self.assertTrue(
                all(
                    (
                        c['usage']['completion_tokens_details']['reasoning_tokens']
                        == 121
                        for c in resumed['api_calls']
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, 'different case inputs'):
                pipeline.run(image, 'Make the cube blue.', 2)

    def test_from_source_and_resume_without_historical_data(self):
        with tempfile.TemporaryDirectory() as directory:
            config = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
            config['output_dir'] = directory
            prompts = {p.stem: p.read_text() for p in (ROOT / 'prompts').glob('*.txt')}
            client = MockClient()
            pipeline = Pipeline(config, prompts, client, MockEditor(), NoSegmenter())
            image = Path(directory) / 'source.png'
            save(image, np.zeros((32, 32, 3), dtype='uint8'))
            output = pipeline.run(image, 'Make the cube red.', 2)
            trace = json.loads((output.parent / 'trajectory.json').read_text())
            self.assertEqual(trace['refocus']['status'], 'skipped_all_pass')
            self.assertEqual(trace['anchor']['mode'], 'grounding_global')
            self.assertEqual(len(trace['generations']), 5)
            self.assertEqual(len(trace['generation_attempts']), 5)
            self.assertTrue(all((r['status'] == 'ok' for r in trace['generation_attempts'])))
            self.assertEqual(trace['repair'][1]['reason'], 'skipped_no_target')
            count = len(client.calls)
            pipeline.run(image, 'Make the cube red.', 2)
            self.assertEqual(len(client.calls), count)
            resumed = json.loads((output.parent / 'trajectory.json').read_text())
            self.assertEqual(resumed['generation_attempts'], trace['generation_attempts'])
            self.assertEqual(resumed['judgments'], trace['judgments'])
            self.assertEqual(resumed['generations'], trace['generations'])

    def test_local_anchor_review_retries_and_publishes_selected_pixels(self):
        class ReviewClient(MockClient):
            fail = True

            def call(self, role, prompt, images, validator):
                if role == 'anchor_ground':
                    self.calls.append(role)
                    return validator({'scope': 'local', 'regions': [
                        {'side': 'both', 'box_2d': [100, 100, 600, 600]}]})
                if role == 'base_verifier' and np.all(images[1] == 77):
                    self.calls.append(role)
                    if self.fail:
                        raise ParseFailure('interrupted final review')
                    return validator({'results': [{'id': '1.1', 'answer': 'No'}]})
                return super().call(role, prompt, images, validator)

        with tempfile.TemporaryDirectory() as directory:
            config = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
            config['output_dir'] = directory
            prompts = {p.stem: p.read_text() for p in (ROOT / 'prompts').glob('*.txt')}
            client = ReviewClient()
            pipeline = Pipeline(config, prompts, client, MockEditor(), NoSegmenter())
            source = Path(directory) / 'source.png'
            save(source, np.zeros((32, 32, 3), dtype='uint8'))
            composite = np.full((32, 32, 3), 77, dtype='uint8')
            folder = Path(directory) / '2'
            with patch.object(pipeline, 'anchor', return_value=(
                    composite, '', np.ones((32, 32), dtype=bool))):
                with self.assertRaises(ParseFailure):
                    pipeline.run(source, 'Make the cube red.', 2)
                self.assertFalse((folder / 'final.png').exists())
                pending = json.loads((folder / 'trajectory.pending.json').read_text())
                self.assertEqual(pending['anchor_review']['status'], 'pending')
                client.fail = False
                final = pipeline.run(source, 'Make the cube red.', 2)
            trace = json.loads((folder / 'trajectory.json').read_text())
            self.assertEqual(trace['anchor_review']['decision'], 'revert_regress')
            self.assertEqual(client.calls.count('anchor_ground'), 1)
            chosen = trace['refinement_selection']['chosen_candidate']
            self.assertEqual(final.read_bytes(), (folder / 'candidates' / (chosen + '.png')).read_bytes())

    def repair_run(self, fail):
        with tempfile.TemporaryDirectory() as directory:
            config = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
            config['output_dir'] = directory
            prompts = {p.stem: p.read_text() for p in (ROOT / 'prompts').glob('*.txt')}
            client = RepairClient(fail)
            pipeline = Pipeline(config, prompts, client, MockEditor(), EmptySegmenter())
            image = Path(directory) / 'source.png'
            save(image, np.zeros((32, 32, 3), dtype='uint8'))
            output = pipeline.run(image, 'Make the cube red.', 2)
            trace = json.loads((output.parent / 'trajectory.json').read_text())
            return (trace, client.calls)

    def test_local_repair_acceptance_and_fixed_target(self):
        trace, calls = self.repair_run(False)
        self.assertTrue(trace['repair'][0]['accepted'])
        self.assertEqual(trace['repair'][1]['reason'], 'skipped_no_target')
        self.assertIn('refocus_0', trace['refinement_selection']['scores'])

    def test_failed_repair_verification_still_checks_preservation(self):
        trace, calls = self.repair_run(True)
        self.assertFalse(trace['repair'][0]['accepted'])
        self.assertEqual(trace['repair'][0]['reason'], 'verification_or_registration_failed')
        self.assertEqual(trace['repair'][0]['guard_before']['status'], 'ok')
        self.assertEqual(trace['repair'][0]['guard_after']['status'], 'ok')
        # This editor emits identical pixels, so the three logical checks share one request.
        self.assertEqual(calls.count('preservation'), 1)
if __name__ == '__main__':
    unittest.main()
