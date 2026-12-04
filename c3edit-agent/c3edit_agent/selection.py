"""Score candidates and apply deterministic ranking and pairwise selection."""

import re
from .validation import checks, score, verify_result
ORDER = (
    'direct_0',
    'direct_1',
    'instruction_enhancement',
    'instruction_enhancement_preserve',
    'multi_step',
    'refocus_0',
    'refocus_1'
)


def choose(scores, comparison=None, order=ORDER):
    ranked = sorted(scores, key=lambda name: (-scores[name], order.index(name)))
    pair = ranked[:2]
    triggered = len(pair) == 2 and scores[pair[0]] - scores[pair[1]] <= 0.5
    if triggered and comparison and (comparison.get('status') == 'ok'):
        chosen = comparison['chosen']
        if chosen not in pair:
            raise ValueError('Comparison winner outside presented pair')
    else:
        chosen = ranked[0] if scores[ranked[0]] >= 0 else 'direct_0'
    return {
        'chosen_candidate': chosen,
        'ranked': ranked,
        'pair': pair,
        'comparison_triggered': triggered
    }


def comparison_order(case_id, pair):
    return pair if case_id % 2 == 0 else list(reversed(pair))


def category(question):
    text = question.lower()
    number = re.search(
        ('\\b(?:\\d+|one|two|three|four|five|six|seven|eight|nine|ten|el' 'even|twelve)\\b'),
        text
    )
    plural = re.search(
        ('\\b(?!is\\b|was\\b|has\\b|does\\b|this\\b|its\\b|his\\b|as\\b)[a-z]+s' '\\b'),
        text
    )
    if (
        'exactly' in text or (
            number and (re.search('\\b(?:how many|number|count)\\b', text) or plural)
        )
    ):
        return 'count'
    if (
        re.search('["\\u201c\\u201d\\u2018\\u2019\\\']', text) or re.search(
            '\\b(?:text|word|letters|reads|written|sign says)\\b',
            text
        )
    ):
        return 'text'
    if (
        re.search(
            (
                '\\b(?:left|right|above|below|under|on top|next '
                'to|between|behind|in front|beside|center|corner|edge|near)\\b'
            ),
            text
        )
    ):
        return 'spatial'
    return 'other'


def answer_map(data, plan):
    return {
        str(r['id']): 'Yes'
        if r.get('answer')
        == 'Yes'
        else 'No'
        for r in data.get('results', [])
        if 'id' in r
    } if plan else {}


def full_score(answers, plan, baseline):
    if plan is None:
        return baseline.get('score', -1)
    if baseline.get('status') != 'ok' and (not answers):
        return -1
    return score({'results': [{'id': k, 'answer': v} for k, v in answers.items()]}, plan)


def targeted_result(data, selected):
    verify_result(data)
    expected = {item[0] for item in selected}
    found = [str(r.get('id')) for r in data['results']]
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError('Special check IDs must match exactly')
    if (
        any(
            (
                r.get('answer') not in ('Yes', 'No')
                or not isinstance(r.get('evidence'), str)
                or (not r['evidence'].strip())
                for r in data['results']
            )
        )
    ):
        raise ValueError('Missing answer/evidence')
    return data


def edit_scores(plan, answers):
    if not plan:
        return {}
    grouped = {e['id']: [] for e in plan['edits']}
    for key, edit, _ in checks(plan):
        grouped[edit].append(answers.get(key) == 'Yes')
    return {edit: sum(v) / len(v) for edit, v in grouped.items()}
