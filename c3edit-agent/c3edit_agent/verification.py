"""Prompt rendering and injectable candidate judgment."""

from .validation import checks, requirements, verify_result, score
from .selection import category, targeted_result, answer_map
from .errors import ParseFailure
PLACEHOLDER = '{CHECKLIST_ITEMS}'


def render_checks(template, instruction, plan, focused=None):
    text = requirements(plan) if focused is None else '\n'.join(
        (f'[{k}] {q}' for k, _, q, _ in focused)
    )
    return template.replace('{final_instruction}', instruction).replace(PLACEHOLDER, text)


def render_compare(template, instruction, plan):
    return template.replace('{final_instruction}', instruction).replace(
        '{CHECKLIST_ITEMS}',
        requirements(plan)
    )


def render_preservation(template, instruction, questions):
    return template.replace('{final_instruction}', instruction).replace(
        '{PRESERVATION_CHECKLIST}',
        '\n'.join((f"[{q['qid']}] {q['question']}" for q in questions))
    )


def focused_checks(plan):
    return [(k, e, q, category(q)) for k, e, q in checks(plan) if category(q) != 'other']


def base(
    client,
    prompts,
    source,
    image,
    instruction,
    plan,
    role='base_verifier',
    strict_parse=False
):
    try:
        data = client.call(
            role,
            render_checks(prompts['verify'], instruction, plan),
            [source, image],
            verify_result
        )
        return {'status': 'ok', 'results': data['results'], 'score': score(data, plan)}
    except ParseFailure:
        if strict_parse:
            raise
        return {'status': 'failed', 'results': [], 'score': -1}


def targeted(
    client,
    prompts,
    source,
    image,
    instruction,
    plan,
    prior,
    enabled=True,
    role='targeted_verifier',
    *,
    strict_parse=False
):
    answers = answer_map(prior, plan)
    focused = focused_checks(plan) if enabled else []
    evidence = []
    if focused:
        try:
            data = client.call(
                role,
                render_checks(prompts['targeted'], instruction, plan, focused),
                [source, image],
                lambda d: targeted_result(d, focused)
            )
            evidence = data['results']
            answers.update({str(r['id']): r['answer'] for r in evidence})
        except ParseFailure:
            if strict_parse:
                raise
    return {
        'answers': answers,
        'evidence': evidence,
        'score': score(
            {'results': [{'id': k, 'answer': v} for k, v in answers.items()]},
            plan
        ) if prior['status'] == 'ok' or answers else -1
    }
