"""Exercise the scope/regression review protocol with recorded-style responses and no API calls."""
from pathlib import Path
import unittest

from c3edit_agent.anchor_review import review
from c3edit_agent.errors import ParseFailure, PendingCase


class AnchorReviewTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'prompts'
        self.prompts = {p.stem: p.read_text() for p in root.glob('*.txt')}
        self.images = [object(), object(), object()]
        self.instruction = 'Change the material of the left box to wood.'
        self.plan = {'edits': [{'id': 1, 'checks': ['Is the left box wooden?']}]}
        self.before = {'1.1': 'Yes'}
        self.responses = {
            'anchor_ground': {'scope': 'local', 'regions': [
                {'side': 'both', 'box_2d': [20, 35, 60, 85]}]},
            'base_verifier': {'results': [{'id': '1.1', 'answer': 'No'}]},
            'targeted_verifier': {'results': [{'id': '1.1', 'answer': 'Yes', 'evidence': 'wood grain'}]},
        }
        self.calls = []

    def call(self, role, prompt, images, validator):
        self.calls.append(role)
        self.assertIn(self.instruction, prompt)
        self.assertEqual(images, [self.images[0], self.images[1 if role == 'anchor_ground' else 2]])
        response = self.responses[role]
        if isinstance(response, BaseException):
            raise response
        return validator(response)

    def select(self):
        return review(self, self.prompts, *self.images, self.instruction, self.plan, self.before)

    def test_global_returns_preanchor_without_b2(self):
        self.responses['anchor_ground'] = {'scope': 'global', 'regions': []}
        selected, evidence = self.select()
        self.assertIs(selected, self.images[1])
        self.assertEqual(evidence['decision'], 'revert_global')
        self.assertEqual(self.calls, ['anchor_ground'])

    def test_targeted_positive_overrides_base_negative(self):
        selected, evidence = self.select()
        self.assertIs(selected, self.images[2])
        self.assertEqual(evidence['decision'], 'keep_anchor')
        self.assertEqual(self.calls, ['anchor_ground', 'base_verifier', 'targeted_verifier'])

    def test_targeted_negative_reverts_a_previously_positive_check(self):
        self.responses['base_verifier']['results'][0]['answer'] = 'Yes'
        self.responses['targeted_verifier']['results'][0]['answer'] = 'No'
        selected, evidence = self.select()
        self.assertIs(selected, self.images[1])
        self.assertEqual((evidence['decision'], evidence['regression_flipped']), ('revert_regress', ['1.1']))

    def test_ordinary_check_uses_only_base_and_missing_yes_reverts(self):
        self.plan['edits'][0]['checks'] = ['Is the box wooden?']
        self.responses['base_verifier'] = {'results': []}
        selected, evidence = self.select()
        self.assertIs(selected, self.images[1])
        self.assertEqual(evidence['regression_flipped'], ['1.1'])
        self.assertEqual(self.calls, ['anchor_ground', 'base_verifier'])

    def test_failure_cannot_publish_a_decision(self):
        for role in self.responses:
            saved = self.responses[role]
            for error in (ParseFailure, PendingCase):
                with self.subTest(role=role, error=error):
                    self.responses[role] = error('retry')
                    with self.assertRaises(error):
                        self.select()
            self.responses[role] = saved
