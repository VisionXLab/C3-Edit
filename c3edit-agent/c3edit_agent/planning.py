"""Four planning calls, with independently retained valid multi-step parts."""

from .validation import planner_result, partial_plan
from .llm_client import ParseFailure
RISK_TYPES = {'same_category_neighbor', 'nearby_person', 'nearby_text', 'target_unmentioned_part'}


def question_result(data):
    rows = data.get('questions')
    if not isinstance(rows, list) or not 3 <= len(rows) <= 8:
        raise ValueError('Expected 3-8 preservation questions')
    for row in rows:
        if (
            not isinstance(row, dict) or any(
                (
                    not isinstance(row.get(k), str)
                    or not row[k].strip()
                    for k in ('q', 'entity', 'risk_type')
                )
            ) or row['risk_type'] not in RISK_TYPES or (not row['q'].strip().endswith('?'))
        ):
            raise ValueError('Invalid preservation question')
    if len({r['q'].strip() for r in rows}) != len(rows):
        raise ValueError('Duplicate preservation question')
    return rows


def enhancement_result(data):
    edits, keep = (data.get('enhanced_edits'), data.get('keep_list'))
    if (
        not isinstance(edits, list) or not 1 <= len(edits) <= 12 or any(
            (not isinstance(s, str) or not s.strip() for s in edits)
        )
    ):
        raise ValueError('Invalid enhanced edits')
    if (
        not isinstance(keep, list) or len(keep) > 6 or any(
            (not isinstance(s, str) or not s.strip() for s in keep)
        )
    ):
        raise ValueError('Invalid keep_list')
    return {'enhanced_edits': [s.strip() for s in edits], 'keep_list': [s.strip() for s in keep]}


def enhanced_instruction(edits):
    # Period is intentional; multi-step instructions use a colon.
    return 'Apply all of the following edits to the image.\n' + '\n'.join(
        (f'{i}. {e}' for i, e in enumerate(edits, 1))
    )


def edit_lines(plan, scope=False):
    return '\n'.join(
        (
            f"[{e['id']}] " + (
                f"({e['scope']}) " if scope else ''
            ) + e['explicit_text'] for e in plan['edits']
        )
    )


def render_questions(template, instruction, plan):
    return template.rstrip('\n').replace('{final_instruction}', instruction).replace(
        '{EDIT_ITEMS}',
        edit_lines(plan)
    )


def render_instruction_enhancement(template, instruction, plan, questions):
    return render_questions(template, instruction, plan).replace(
        '{PRESERVATION_QUESTIONS}',
        '\n'.join(('- ' + q['q'] for q in questions))
    )


def render_multi_step_decomposition(template, instruction, plan):
    return template.rstrip('\n').replace('{final_instruction}', instruction).replace(
        '{SCOPED_EDIT_ITEMS}',
        edit_lines(plan, True)
    )


def _valid(validator, value):
    try:
        validator(value)
        return True
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return False


def _request(client, role, prompt, source, validator, *, attempt=0, fresh=False,
             max_requests=None, cache_accept=None):
    options = {'logical_attempt': attempt, 'bypass_cache': fresh,
               'max_requests': max_requests, 'cache_accept': cache_accept}
    if hasattr(client, 'planning_call'):
        return client.planning_call(role, prompt, [source], validator, **options)
    if attempt and hasattr(client, 'retry_call'):
        return client.retry_call(role, prompt, [source], validator, **options)
    return client.call(role, prompt, [source], validator)


def _record(client, role, **state):
    if hasattr(client, 'record_planning'):
        client.record_planning(role, **state)


def _remember(client, role, prompt, source, result):
    if hasattr(client, 'remember_success'):
        client.remember_success(role, prompt, [source], result)


def plan(client, prompts, source, instruction):
    """Retain normal planning and recover explicitly from incomplete or failed plans."""
    decompose_prompt = prompts['decompose'].replace('{final_instruction}', instruction)
    decomposition = None
    decomposition_errors = []
    for attempt in range(3):
        try:
            decomposition = _request(
                client, 'decompose', decompose_prompt, source,
                lambda data: planner_result(data, instruction), attempt=attempt,
                fresh=attempt > 0, max_requests=1 if attempt else None,
                cache_accept=lambda data: _valid(
                    lambda value: planner_result(value, instruction), data
                ),
            )
            if attempt:
                _remember(client, 'decompose', decompose_prompt, source, decomposition)
            decomposition['status'] = 'ok'
            break
        except ParseFailure as error:
            decomposition_errors.append(str(error))
            _record(client, 'decompose', status='retrying', valid=None,
                    logical_attempts=attempt + 1, errors=list(decomposition_errors))
    if decomposition is None:
        decomposition = {'status': 'failed', 'edits': [],
                         'error': decomposition_errors[-1]}
        _record(client, 'decompose', status='failed', valid=False,
                logical_attempts=3, errors=decomposition_errors)
        for role in ('preservation_questions', 'instruction_enhancement_plan', 'multi_step_plan'):
            _record(client, role, status='not_run_plan_failed', valid=None)
        return {
            'decomposition': decomposition, 'early_questions': [],
            'instruction_enhancement_plan': {'status': 'not_run_plan_failed', 'enhanced_edits': [], 'keep_list': []},
            'enhanced_instruction': instruction, 'preservation_questions': None, 'steps': None,
            'plan_failed': True, 'multi_step_plan_failed': False,
            'degradation_reason': 'decomposition_invalid_after_retries',
        }
    _record(client, 'decompose', status='valid', valid=True,
            logical_attempts=attempt + 1, errors=decomposition_errors)
    try:
        early = _request(
            client, 'preservation_questions',
            render_questions(prompts['preservation_questions'], instruction, decomposition),
            source, question_result,
            cache_accept=lambda value: _valid(question_result, {'questions': value}),
        )
        _record(client, 'preservation_questions', status='valid', valid=True, count=len(early))
    except ParseFailure as error:
        early = []
        _record(client, 'preservation_questions', status='failed', valid=False, error=str(error))
    try:
        enhancement = _request(
            client, 'instruction_enhancement_plan',
            render_instruction_enhancement(prompts['instruction_enhancement_plan'], instruction, decomposition, early),
            source, enhancement_result, cache_accept=lambda value: _valid(enhancement_result, value),
        )
        text = enhanced_instruction(enhancement['enhanced_edits'])
        _record(client, 'instruction_enhancement_plan', status='valid', valid=True)
    except ParseFailure as error:
        text = ('Apply all of the following edits to the image:\n' + '\n'.join(
            f"{i}. {edit['explicit_text']}" for i, edit in enumerate(decomposition['edits'], 1)
        )) if decomposition['edits'] else instruction
        enhancement = {'status': 'failed', 'enhanced_edits': [], 'keep_list': []}
        _record(client, 'instruction_enhancement_plan', status='fallback', valid=False, error=str(error))
    combined = {'preservation_questions': None, 'steps': None}
    multi_step_prompt = render_multi_step_decomposition(prompts['multi_step_decomposition_plan'], instruction, decomposition)
    ids = [edit['id'] for edit in decomposition['edits']]

    def complete_response(value):
        try:
            parts = partial_plan(value, ids)
            return all(parts[key] is not None for key in combined)
        except (ValueError, KeyError, TypeError, AttributeError):
            return False

    joint_errors = []
    for attempt in range(2):
        try:
            data = _request(
                client, 'multi_step_plan', multi_step_prompt, source, lambda value: value,
                attempt=attempt, fresh=attempt > 0, cache_accept=complete_response,
            )
            parts = partial_plan(data, ids)
            for key in combined:
                if combined[key] is None and parts[key] is not None:
                    combined[key] = parts[key]
            errors = {key: value for key, value in parts.items() if key.endswith('_error')}
            if errors:
                joint_errors.append({'logical_attempt': attempt, **errors})
        except ParseFailure as error:
            joint_errors.append({'logical_attempt': attempt, 'parse_error': str(error)})
        complete = all(value is not None for value in combined.values())
        _record(client, 'multi_step_plan', status='valid' if complete else 'retrying',
                valid=True if complete else None, logical_attempts=attempt + 1,
                preservation_valid=combined['preservation_questions'] is not None,
                steps_valid=combined['steps'] is not None, errors=list(joint_errors))
        if complete:
            if attempt:
                _remember(client, 'multi_step_plan', multi_step_prompt, source, combined)
            break
    if not complete:
        _record(client, 'multi_step_plan', status='failed', valid=False,
                logical_attempts=2,
                preservation_valid=combined['preservation_questions'] is not None,
                steps_valid=combined['steps'] is not None, errors=joint_errors)
    return {
        'decomposition': decomposition, 'early_questions': early, 'instruction_enhancement_plan': enhancement,
        'enhanced_instruction': text, **combined, 'plan_failed': False, 'multi_step_plan_failed': not complete,
    }
