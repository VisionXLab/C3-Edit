"""Validate model responses and construct the fixed instruction/check formats."""

import re
from collections import Counter


def norm(s):
    return ' '.join(s.lower().split())


def planner_result(data, instruction):
    edits = data.get('edits')
    if not isinstance(edits, list) or not 1 <= len(edits) <= 12:
        raise ValueError('edit_count')
    ids = []
    spans = []
    for e in edits:
        if type(e.get('id')) is not int or not 1 <= e['id'] <= 12:
            raise ValueError('edit_id')
        ids.append(e['id'])
        for key in ['source_span', 'explicit_text']:
            if not isinstance(e.get(key), str) or not e[key].strip():
                raise ValueError(key)
        if norm(e['source_span']) not in norm(instruction):
            raise ValueError('source_span_not_substring')
        if e.get('scope') not in ['local', 'global']:
            raise ValueError('scope')
        if (
            not isinstance(e.get('checks'), list) or not e['checks'] or any(
                (not isinstance(x, str) or not x.strip() for x in e['checks'])
            )
        ):
            raise ValueError('checks')
        spans.append(e['source_span'])
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate_edit_id')
    words = [w for w in re.findall('\\b\\w+\\b', norm(instruction)) if len(w) >= 3]
    present = set(re.findall('\\b\\w+\\b', norm(' '.join(spans))))
    coverage = sum((w in present for w in words)) / len(words) if words else 1.0
    if coverage < 0.85:
        raise ValueError('coverage_below_85_percent')
    return {'edits': sorted(edits, key=lambda e: e['id']), 'coverage': coverage}


def checks(plan):
    return [
        (f"{e['id']}.{i}", e['id'], q) for e in plan['edits'] for i,
        q in enumerate(e['checks'], 1)
    ]


def requirements(plan):
    return '\n'.join((f'[{id}] {q}' for id, _, q in checks(plan))) if plan else ''


def verify_result(data):
    if not isinstance(data.get('results'), list):
        raise ValueError('results')
    seen = set()
    for row in data['results']:
        if not isinstance(row, dict):
            raise ValueError('result_row')
        check_id = row.get('id')
        if not isinstance(check_id, str) or not check_id.strip():
            raise ValueError('missing_check_id')
        if check_id != check_id.strip() or any(ord(char) < 32 for char in check_id):
            raise ValueError('invalid_check_id')
        if check_id in seen:
            raise ValueError('duplicate_check_id')
        seen.add(check_id)
        if row.get('answer') not in ('Yes', 'No'):
            raise ValueError('invalid_check_answer')
    return data


def score(data, plan):
    if plan is None:
        return sum((r.get('answer') == 'Yes' for r in data['results']))
    expected = checks(plan)
    answers = {}
    for r in data['results']:
        id = r.get('id')
        if id in answers:
            raise ValueError('duplicate_check_id')
        answers[id] = 'Yes' if r.get('answer') == 'Yes' else 'No'
    per = {}
    for id, edit, q in expected:
        per.setdefault(edit, []).append(answers.get(id, 'No') == 'Yes')
    return sum((sum(v) / len(v) for v in per.values()))


def compare_result(data):
    if data.get('winner') not in ['A', 'B']:
        raise ValueError('winner')
    return data


def ground_result(data):
    if data.get('scope') not in ['local', 'global'] or not isinstance(data.get('regions'), list):
        raise ValueError('ground_scope')
    for r in data['regions']:
        b = r.get('box_2d')
        if (
            not isinstance(b, list) or len(b) != 4 or any(
                (type(v) is not int or not 0 <= v <= 1000 for v in b)
            )
        ):
            raise ValueError('box')
        if b[0] >= b[2] or b[1] >= b[3] or r.get('side') not in ['original', 'edited', 'both']:
            raise ValueError('box_order')
    if data['scope'] == 'local' and (not data['regions']):
        raise ValueError('empty_local_boxes')
    return data


def valid_id(value, ids):
    return type(value) is int and value in ids


def questions(data, ids):
    rows = data['preservation_questions']
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError('Expected at least three preservation questions')
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Question must be an object')
        qid = row.get('qid')
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise ValueError('Invalid or duplicate qid')
        seen.add(qid)
        if row.get('severity') not in ('significant', 'minor'):
            raise ValueError('Invalid severity')
        if (
            'edit_id' not in row or (
                row['edit_id'] is not None and (not valid_id(row['edit_id'], ids))
            )
        ):
            raise ValueError('Invalid edit_id')
        if (
            any(
                (
                    not isinstance(row.get(k), str)
                    or not row[k].strip()
                    for k in ('question', 'keep')
                )
            )
        ):
            raise ValueError('Empty question/keep')
    if len(rows) > 10:
        rows = sorted(rows, key=lambda r: r['severity'] != 'significant')[:10]
    if (
        any(
            (
                n > 3 for key,
                n in Counter((r['edit_id'] for r in rows if r['edit_id'] is not None)).items()
            )
        )
    ):
        raise ValueError('More than three questions per edit')
    return rows


def steps(data, ids):
    rows = data['steps']
    if not isinstance(rows, list) or not 1 <= len(rows) <= 3:
        raise ValueError('Expected one to three steps')
    found = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or type(row.get('step')) is not int or row['step'] != i:
            raise ValueError('Invalid step numbering')
        if row.get('kind') not in KINDS or (i != 1 and row['kind'].startswith('whole_image_')):
            raise ValueError('Invalid step kind/order')
        edits = row.get('edit_ids')
        if not isinstance(edits, list) or not edits or any((not valid_id(e, ids) for e in edits)):
            raise ValueError('Invalid step edit_ids')
        found.extend(edits)
    if Counter(found) != Counter(ids):
        raise ValueError('Every edit must appear exactly once')
    return rows


def partial_plan(data, ids):
    result = {}
    for name, validator in (('preservation_questions', questions), ('steps', steps)):
        try:
            result[name] = validator(data, ids)
        except (ValueError, KeyError, TypeError) as error:
            result[name] = None
            result[name + '_error'] = str(error)
    return result


def append_keep(instruction, phrases):
    return instruction + (
        '\nAlso keep the following unchanged: ' + '; '.join(phrases) + '.' if phrases else ''
    )


def preserve_instruction(instruction, pq):
    phrases = [
        q['keep'] for q in pq if q['severity'] == 'significant' and q['edit_id'] is not None
    ][:4]
    return append_keep(instruction, phrases) if phrases else None


def step_plan(plan, step):
    return {**plan, 'edits': [e for e in plan['edits'] if e['id'] in step['edit_ids']]}


def step_instruction(plan):
    edits = sorted(plan['edits'], key=lambda e: e['id'])
    if len(edits) == 1:
        return edits[0]['explicit_text']
    return 'Apply all of the following edits to the image:\n' + '\n'.join(
        (f"{i}. {e['explicit_text']}" for i, e in enumerate(edits, 1))
    )


def guard_result(data, pq):
    rows = data['results']
    if not isinstance(rows, list) or any((not isinstance(r, dict) for r in rows)):
        raise ValueError('Invalid results')
    ids = [r.get('qid') for r in rows]
    if len(ids) != len(pq) or set(ids) != {q['qid'] for q in pq}:
        raise ValueError('Missing/duplicate/unexpected qid')
    normalized, empty = ([], [])
    for row in rows:
        if row.get('answer') not in ('Yes', 'No') or not isinstance(row.get('change'), str):
            raise ValueError('Invalid answer/change')
        value = dict(row)
        if value['answer'] == 'No' and (not value['change'].strip()):
            value['answer'] = 'Yes'
            empty.append(value['qid'])
        normalized.append(value)
    return {'results': normalized, 'no_without_change': empty}


def regressions(before, after, pq):
    a = {r['qid']: r['answer'] for r in before['results']}
    b = {r['qid']: r['answer'] for r in after['results']}
    return [
        q['qid']
        for q in pq
        if q['severity']
        == 'significant'
        and a[q['qid']]
        == 'Yes'
        and (b[q['qid']] == 'No')
    ]
KINDS = {'local', 'whole_image_tone', 'whole_image_other'}
CATEGORIES = {'TONE_GLOBAL', 'GLOBAL_OTHER', 'ATTRIBUTE', 'GEOMETRIC'}


def classification_result(data, plan):
    edits = data['edits']
    if not isinstance(edits, list) or len(edits) != len(plan['edits']):
        raise ValueError('Wrong number of classified edits')
    ids = [str(row['id']) for row in edits]
    if len(set(ids)) != len(ids) or set(ids) != {str(e['id']) for e in plan['edits']}:
        raise ValueError('Missing or duplicate planner IDs')
    for row in edits:
        if row['category'] not in CATEGORIES:
            raise ValueError('Unknown category')
        for field in ('target_boxes', 'result_boxes'):
            boxes = row[field]
            if (
                not isinstance(boxes, list) or any(
                    (
                        not isinstance(b, list) or len(b) != 4 or any(
                            (type(v) is not int or not 0 <= v <= 1000 for v in b)
                        ) or (b[0] >= b[2]) or (b[1] >= b[3]) for b in boxes
                    )
                )
            ):
                raise ValueError('Invalid normalized boxes')
        if (
            row['category'] in ('TONE_GLOBAL', 'GLOBAL_OTHER') and (
                row['target_boxes'] or row['result_boxes']
            )
        ):
            raise ValueError('Global edits must have no boxes')
        if row['category'] in ('ATTRIBUTE', 'GEOMETRIC') and (not row['target_boxes']):
            raise ValueError('Local edit missing target boxes')
    return {'edits': sorted(edits, key=lambda row: int(row['id']))}


def locate_result(data):
    if data.get('status') not in ('ok', 'not_localizable'):
        raise ValueError('location status')
    boxes = data.get('boxes', [])
    if data['status'] == 'ok' and (not isinstance(boxes, list) or not boxes):
        raise ValueError('missing boxes')
    for row in boxes:
        box = row.get('box_2d')
        if (
            not isinstance(box, list) or len(box) != 4 or any(
                (type(x) is not int or not 0 <= x <= 1000 for x in box)
            )
        ):
            raise ValueError('invalid box')
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError('invalid box order')
    return data
