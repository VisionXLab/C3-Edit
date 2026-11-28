"""Deterministic instruction construction; generation always starts at source."""


def instruction(plan, scores, original):
    if plan is None:
        return {
            'status': 'fallback_original',
            'instruction': original,
            'failed_edits': [],
            'priority_edits': []
        }
    scores = {int(k): v for k, v in scores.items()}
    failed = sorted((e['id'] for e in plan['edits'] if scores[e['id']] < 1))
    if not failed:
        return {
            'status': 'skipped_all_pass',
            'instruction': None,
            'failed_edits': [],
            'priority_edits': []
        }
    priority = sorted(failed, key=lambda i: (scores[i], i))[:4] if len(failed) > 4 else failed
    order = sorted(priority) + sorted((e['id'] for e in plan['edits'] if e['id'] not in priority))
    lookup = {e['id']: e['explicit_text'] for e in plan['edits']}
    text = (
        'Apply all of the following edits to the image. Edits 1 to '
        f'{len(priority)}'
        ' are the most important; make sure they are fully and '
        'exactly completed.\n'
    ) + '\n'.join((f'{n}. {lookup[i]}' for n, i in enumerate(order, 1)))
    return {
        'status': 'ok',
        'instruction': text,
        'failed_edits': failed,
        'priority_edits': priority,
        'order': order
    }
