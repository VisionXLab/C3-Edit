"""Trajectory health accounting, separate from editing quality and decision rules."""
from collections import Counter

PLANNING_ROLES = ('decompose', 'preservation_questions', 'instruction_enhancement_plan', 'multi_step_plan')


def initial():
    return {
        'planning': {role: {'status': 'not_started', 'valid': None} for role in PLANNING_ROLES},
        'api': {}, 'parsed_lenient': False, 'degraded': False,
        'degradation_reasons': [], 'final_generated': False,
    }


def refresh(trace):
    """Summarize cumulative physical attempts and the current planning outcome."""
    health = trace.setdefault('health', initial())
    events = trace.get('api_calls', [])
    statuses = Counter(event.get('status', 'interrupted') for event in events)
    health['api'] = {
        'attempts': len(events), 'successful_attempts': statuses['ok'],
        'parse_error_attempts': statuses['parse_error'],
        'transport_error_attempts': statuses['transport_error'],
        'interrupted_attempts': statuses['interrupted'],
        'any_success': bool(statuses['ok']),
        'all_attempts_succeeded': statuses['ok'] == len(events) if events else None,
    }
    health['parsed_lenient'] = any(event.get('parsed_lenient', False) for event in events)
    reasons = [role + '_invalid' for role, state in health['planning'].items()
               if state.get('valid') is False]
    if trace.get('plan_failed'):
        reasons.append('direct_only_after_decomposition_failure')
    if trace.get('multi_step_plan_failed'):
        reasons.append('joint_planning_incomplete')
    extra = trace.get('degraded_selection', {}).get('degradation_reason')
    if extra:
        reasons.append(extra)
    health['degradation_reasons'] = reasons
    health['degraded'] = bool(reasons)
    return health


def counts(records):
    """Aggregate per-case outcomes without excluding degraded final images."""
    result = {
        'cases': len(records), 'health_available': 0, 'final_generated': 0,
        'plan_failed': 0, 'multi_step_plan_failed': 0, 'degraded': 0, 'parsed_lenient': 0,
        'api_any_success': 0, 'api_all_attempts_succeeded': 0,
        'api_parse_error_attempts': 0, 'api_transport_error_attempts': 0,
        'planning': {role: {'valid': 0, 'invalid': 0, 'not_completed': 0}
                     for role in PLANNING_ROLES},
    }
    for record in records:
        health = record.get('health')
        result['plan_failed'] += bool(record.get('plan_failed'))
        result['multi_step_plan_failed'] += bool(record.get('multi_step_plan_failed'))
        if not health:
            continue
        result['health_available'] += 1
        for key in ('final_generated', 'degraded', 'parsed_lenient'):
            result[key] += bool(health.get(key))
        result['api_any_success'] += bool(health['api'].get('any_success'))
        result['api_all_attempts_succeeded'] += health['api'].get(
            'all_attempts_succeeded'
        ) is True
        for key in ('parse_error_attempts', 'transport_error_attempts'):
            result['api_' + key] += health['api'].get(key, 0)
        for role in PLANNING_ROLES:
            valid = health['planning'].get(role, {}).get('valid')
            key = 'valid' if valid is True else 'invalid' if valid is False else 'not_completed'
            result['planning'][role][key] += 1
    return result
