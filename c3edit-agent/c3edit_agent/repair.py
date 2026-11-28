"""Fixed initial targets, bounded support, score and preservation acceptance."""

from .selection import edit_scores
from .validation import score, regressions


def targets(plan, answers):
    if not plan:
        return []
    scores = edit_scores(plan, answers)
    return sorted(
        [e for e in plan['edits'] if e['scope'] == 'local' and scores[e['id']] < 1],
        key=lambda e: (scores[e['id']], e['id'])
    )[:2]


def target_for(plan, initial, current, attempt):
    fixed = targets(plan, initial)
    target = fixed[attempt - 1] if len(fixed) >= attempt else None
    if target and edit_scores(plan, current).get(target['id']) == 1:
        target = None
    return target


def accept(plan, before, after, questions=(), guard_before=None, guard_after=None):
    vector = lambda answers: {'results': [{'id': k, 'answer': v} for k, v in answers.items()]}
    old, new = (score(vector(before), plan), score(vector(after), plan))
    preserved = all((after.get(k) == 'Yes' for k, v in before.items() if v == 'Yes'))
    accepted = new > old and preserved
    reason = 'accepted' if accepted else 'score_not_higher' if new <= old else 'prior_yes_lost'
    guard_ok = guard_before and guard_after and (
        guard_before.get('status') == 'ok'
    ) and (guard_after.get('status') == 'ok')
    lost = regressions(guard_before, guard_after, questions) if guard_ok else []
    if accepted and lost:
        accepted, reason = (False, 'rejected_preservation')
    return {
        'accepted': accepted,
        'reason': reason,
        'score_before': old,
        'score_after': new,
        'answers_after': after if accepted else before,
        'regressed_qids': lost,
        'guard_skipped': not bool(guard_ok)
    }
