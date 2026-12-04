"""From-source orchestration with injectable clients, editors and segmenters."""

from pathlib import Path
import hashlib
import json
import math
import threading
import time
import numpy as np
from . import anchor_review, anchoring, planning, refocus, repair, verification
from .selection import choose, comparison_order, edit_scores, ORDER
from .validation import (
    checks,
    compare_result,
    guard_result,
    ground_result,
    classification_result,
    locate_result,
    preserve_instruction,
    step_plan,
    step_instruction
)
from .candidates.multi_step_decomposition import retry_needed, retained, writeback_mode, writeback
from .candidates.direct_editing import offsets as direct_offsets
from .candidates.instruction_enhancement import enhanced_instructions
from .compositing import local_masks, corrected_box_mask, morph, change_support, repair_composite
from .segmentation import SAM2Segmenter, LockedSegmenter, normalized_box_to_pixels
from .editor import create_editor, edit_prompt
from .llm_client import Client, ParseFailure, PendingCase
from .health import PLANNING_ROLES, initial as initial_health, refresh as refresh_health
from .utils import rgb, save, write, sha, digest, align
from .cache import Cache
from .parameters import validate as validate_parameters


class Pipeline:

    def __init__(self, config, prompts, client=None, editor=None, segmenter=None):
        validate_parameters(config)
        self.config, self.prompts = (config, prompts)
        self.client = client or Client(config)
        self.editor = editor or create_editor(config['editor'])
        self.segmenter = segmenter or LockedSegmenter(SAM2Segmenter(config['sam'], Path('.')))
        self.local = threading.local()
        self.implementation = {
            name: sha(Path(__file__).with_name(name + '.py')) for name in (
                'pipeline',
                'planning',
                'verification',
                'selection',
                'refocus',
                'repair',
                'anchoring',
                'anchor_review',
                'validation',
                'compositing',
                'editor',
                'registration',
                'llm_client',
                'segmentation',
                'utils',
                'health',
            )
        }
        backend_name = config['editor'].get('backend', 'qwen_local')
        backend_file_map = {
            'qwen_local': 'qwen_local.py',
            'flux_local': 'flux_local.py',
            'openai_api': 'openai_api.py',
        }
        if backend_name in backend_file_map:
            self.implementation[f'backend_{backend_name}'] = sha(
                Path(__file__).with_name('backends') / backend_file_map[backend_name]
            )
        if isinstance(self.client, Client):
            prior_emit = self.client.emit

            def emit(event):
                prior_emit(event)
                if hasattr(self.local, 'trace'):
                    self.local.trace['api_calls'].append(event)
                    if event['role'] in PLANNING_ROLES:
                        state = 'response_received' if event.get('status') == 'ok' else (
                            event.get('status', 'interrupted')
                        )
                        self.local.trace['health']['planning'][event['role']] = {
                            'status': state, 'valid': None,
                        }
                    refresh_health(self.local.trace)
                    write(self.local.folder / 'trajectory.pending.json', self.local.trace)
            self.client.emit = emit

    def seed(self, case_id, offset):
        return self.config['base_seed'] + case_id + offset * self.config['seed_stride']

    def _signature(self, role, prompt, images, logical_attempt=0):
        signature = {
            'role': role,
            'prompt': prompt,
            'images': [hashlib.sha256(a.tobytes()).hexdigest() for a in images],
            'api': {k: v for k, v in self.config['api'].items() if k != 'api_key_env'},
            'settings': self.config['roles'][role]
        }
        signature['implementation'] = self.implementation
        if logical_attempt:
            signature['logical_attempt'] = logical_attempt
        return signature

    def record_planning(self, role, **state):
        """Persist planning validity even if a later stage is interrupted."""
        self.local.trace.setdefault('health', initial_health())['planning'][role] = state
        refresh_health(self.local.trace)
        write(self.local.folder / 'trajectory.pending.json', self.local.trace)

    def remember_success(self, role, prompt, images, value):
        """Keep an accepted retry/combined plan reusable as a normal successful result."""
        self.local.cache.put(self._signature(role, prompt, images), value)

    def planning_call(self, role, prompt, images, validator, **options):
        return self.call(role, prompt, images, validator, **options)

    def call(self, role, prompt, images, validator, *, logical_attempt=0, bypass_cache=False,
             max_requests=None, cache_accept=None):
        signature = self._signature(role, prompt, images, logical_attempt)

        def reusable(value):
            if isinstance(value, dict) and '__parse_failure__' in value:
                return False
            if role in ('base_verifier', 'step_verifier', 'repair_verifier'):
                try:
                    validator(value)
                except (ValueError, KeyError, TypeError, IndexError):
                    return False
            return cache_accept(value) if cache_accept is not None else True

        def compute():
            started = time.monotonic()
            try:
                options = {}
                if isinstance(self.client, Client) and (
                    logical_attempt or max_requests is not None
                ):
                    options = {'logical_attempt': logical_attempt, 'max_requests': max_requests}
                value = self.client.call(role, prompt, images, validator, **options)
            except ParseFailure as error:
                value = {'__parse_failure__': str(error)}
            record = {
                    'role': role,
                    'prompt': prompt,
                    'input_pixels_sha256': signature['images'],
                    'result': value,
                    'elapsed_seconds': time.monotonic() - started
                }
            if logical_attempt:
                record['logical_attempt'] = logical_attempt
            self.local.trace['judgments'].append(record)
            refresh_health(self.local.trace)
            return value
        value = self.local.cache.get_or_compute(signature, compute, reusable=reusable,
                                                bypass=bypass_cache)
        if isinstance(value, dict) and '__parse_failure__' in value:
            raise ParseFailure(value['__parse_failure__'])
        return value

    def generate(self, name, source, text, offset, subdir=None):
        destination = self.local.folder / (subdir or 'candidates') / (name + '.png')
        signature = {
            'condition_pixels': hashlib.sha256(source.tobytes()).hexdigest(),
            'instruction': text,
            'prompt': edit_prompt(text),
            'seed': self.seed(self.local.case_id, offset),
            'editor': self.config['editor'],
            'implementation': self.implementation
        }
        meta = destination.with_suffix('.json')
        if destination.exists() and meta.exists():
            old = json.loads(meta.read_text(encoding='utf-8'))
            if old['signature'] != signature or sha(destination) != old['output_sha256']:
                raise RuntimeError('Generation cache input/output mismatch')
            output = rgb(destination)
            info = old['generation']
        else:
            attempt = {'name': name, 'seed': signature['seed'], 'status': 'running'}
            self.local.trace['generation_attempts'].append(attempt)
            started = time.monotonic()
            try:
                output, info = self.editor.generate(source, text, signature['seed'], destination)
                attempt['status'] = 'ok'
            except BaseException as error:
                attempt.update(status='failed', error_type=type(error).__name__)
                if hasattr(error, 'details'):
                    attempt['error_details'] = error.details
                raise
            finally:
                if self.config['editor'].get('backend') == 'openai_api':
                    ledger = destination.with_suffix('.api.jsonl')
                    if ledger.exists():
                        attempt['editor_api_calls'] = [
                            json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines() if line
                        ]
                attempt['elapsed_seconds'] = time.monotonic() - started
                write(self.local.folder / 'trajectory.pending.json', self.local.trace)
            write(
                meta,
                {'signature': signature, 'output_sha256': sha(destination), 'generation': info}
            )
        self.local.trace['generations'].append(
            {
                'name': name,
                'image': str(destination),
                'condition_pixels_sha256': signature['condition_pixels'],
                **info
            }
        )
        return output

    def verify(self, image, plan, role='base_verifier', strict=False):
        return verification.base(
            self,
            self.prompts,
            self.local.source,
            image,
            self.local.instruction,
            plan,
            role,
            strict
        )

    def targeted(self, image, plan, prior, enabled=True, role='targeted_verifier'):
        return verification.targeted(
            self,
            self.prompts,
            self.local.source,
            image,
            self.local.instruction,
            plan,
            prior,
            enabled,
            role
        )

    def select(self, images, priors, plan, stage, previous=None):
        """Verify eligible candidates, compare close scores and record the winner."""
        if previous is None:
            top = sorted(priors, key=lambda n: (-priors[n]['score'], ORDER.index(n)))[:3]
            reviews = {n: self.targeted(im, plan, priors[n], n in top) for n, im in images.items()}
        else:
            reviews = dict(previous['reviews'])
            for n in images:
                if n not in reviews:
                    reviews[n] = self.targeted(images[n], plan, priors[n])
        scores = {n: r['score'] for n, r in reviews.items()}
        decision = choose(scores)
        comparison = {'status': 'not_triggered'}
        if decision['comparison_triggered']:
            pair = decision['pair']
            ab = comparison_order(self.local.case_id, pair)
            try:
                data = self.call(
                    'compare',
                    verification.render_compare(
                        self.prompts['compare'],
                        self.local.instruction,
                        plan
                    ),
                    [self.local.source, *[images[n] for n in ab]],
                    compare_result
                )
                comparison = {
                    'status': 'ok',
                    'chosen': ab[0 if data['winner'] == 'A' else 1],
                    **data
                }
            except ParseFailure:
                comparison = {'status': 'failed'}
            decision = choose(scores, comparison)
        name = decision['chosen_candidate']
        row = {
            **decision,
            'comparison': comparison,
            'scores': scores,
            'reviews': reviews,
            'answers': reviews[name]['answers'],
            'edit_scores': edit_scores(plan, reviews[name]['answers'])
        }
        self.local.trace[stage] = row
        return row

    def run_multi_step_decomposition(self, plan, steps):
        """Execute ordered steps with bounded retries and fixed writeback rules."""
        previous = self.local.source
        used = 0
        for step in steps:
            k = step['step']
            sub = step_plan(plan, step)
            text = step_instruction(sub)
            generated = self.generate(
                f'step{k}_first',
                previous,
                text,
                self.config['offsets']['multi_step_first'][k - 1],
                'multi_step'
            )
            first = self.verify(generated, sub, 'step_verifier', True)
            retry = None
            replacement = None
            trigger = retry_needed(first['results'], used)
            if trigger:
                used += 1
                replacement = self.generate(
                    f'step{k}_retry',
                    previous,
                    text,
                    self.config['offsets']['multi_step_retry'][k - 1],
                    'multi_step'
                )
                retry = self.verify(replacement, sub, 'step_verifier', True)
            chosen = retained(first['score'], retry['score'] if retry else None)
            generated = replacement if chosen == 'retry' else generated
            classification = None
            mask = np.zeros(self.local.source.shape[:2], bool)
            if step['kind'] == 'local':
                prompt = self.prompts['classify'].replace(
                    '{EDIT_ITEMS}',
                    planning.edit_lines(sub)
                )
                try:
                    classification = {
                        'status': 'ok',
                        **self.call(
                            'step_classify',
                            prompt,
                            [previous, generated],
                            lambda d: classification_result(d, sub)
                        )
                    }
                except ParseFailure:
                    classification = {'status': 'parse_failed'}
                if writeback_mode('local', classification, mask) == 'local':
                    attr, geom, _, _ = local_masks(
                        previous,
                        generated,
                        classification['edits'],
                        self.segmenter
                    )
                    mask = attr | geom
            mode = writeback_mode(step['kind'], classification, mask)
            output = writeback(self.local.source, previous, generated, mode, mask)
            save(self.local.folder / f'multi_step/step{k}_mask.png', mask.astype('uint8') * 255)
            save(self.local.folder / f'multi_step/step{k}_out.png', output)
            self.local.trace['multi_step'].append(
                {
                    'step': k,
                    'instruction': text,
                    'retry': trigger,
                    'chosen': chosen,
                    'writeback': mode,
                    'mask_area': float(mask.mean()),
                    'first': first,
                    'retry_result': retry
                }
            )
            previous = output
        return previous

    def preservation(self, image, questions):
        if not questions:
            return {'status': 'pq_missing', 'results': []}
        try:
            data = self.call(
                'preservation',
                verification.render_preservation(
                    self.prompts['preservation'],
                    self.local.instruction,
                    questions
                ),
                [self.local.source, image],
                lambda d: guard_result(d, questions)
            )
            return {'status': 'ok', **data}
        except ParseFailure:
            return {'status': 'parse_failed', 'results': []}

    def prepare_repair(self, image, target):
        prompt = self.prompts['repair_location'].replace('{explicit_text}', target['explicit_text'])
        try:
            location = self.call(
                'repair_location',
                prompt,
                [self.local.source, image],
                locate_result
            )
        except ParseFailure:
            return (None, 'location_failed')
        if location['status'] != 'ok':
            return (None, 'not_localizable')
        h, w = image.shape[:2]
        short = min(h, w)
        ops = [
            {'operation_idx': i, 'status': 'found', 'boxes': [box]} for i,
            box in enumerate(location['boxes'], 1)
        ]
        try:
            parts = self.segmenter.segment_operations(image, ops)
            mask = np.zeros((h, w), bool)
            pixels = []
            for i, box in enumerate(location['boxes'], 1):
                b = normalized_box_to_pixels(box['box_2d'], w, h)
                if b is None:
                    continue
                refined, _ = corrected_box_mask(parts[i], parts[i], b, (h, w))
                x1, y1, x2, y2 = b
                px = math.ceil(max(0.15 * (x2 - x1 + 1), 0.01 * short))
                py = math.ceil(max(0.15 * (y2 - y1 + 1), 0.01 * short))
                mask[
                    max(0, y1 - py):min(h, y2 + py + 1),
                    max(0, x1 - px):min(w, x2 + px + 1)
                ] = True
                mask |= refined
                pixels.append(b)
            mask = morph(mask, round(0.01 * short))
        except Exception:
            return (None, 'mask_failed')
        if not pixels or mask.mean() > 0.4:
            return (mask, 'mask_too_large_or_empty')
        return (mask, 'ready')

    def anchor(self, image, lineage, plan, accepted_masks):
        """Apply lineage and scope rules before optional source-image compositing."""
        mask = np.zeros(self.local.source.shape[:2], bool)
        if lineage == 'multi_step':
            return (image, 'multi_step_lineage', mask)
        try:
            ground = {
                'status': 'ok',
                'grounding': self.call(
                    'anchor_ground',
                    self.prompts['anchor'].replace('{final_instruction}', self.local.instruction),
                    [self.local.source, image],
                    ground_result
                )
            }
        except ParseFailure:
            ground = {'status': 'failed'}
        skip = anchoring.mode(lineage, plan, ground)
        if not skip:
            try:
                boxes = []
                ops = []
                for entry in ground['grounding']['regions']:
                    b = normalized_box_to_pixels(entry['box_2d'], image.shape[1], image.shape[0])
                    if b is not None:
                        boxes.append(b)
                        ops.append(
                            {'operation_idx': len(boxes), 'status': 'found', 'boxes': [entry]}
                        )
                if not boxes:
                    raise ValueError('No valid grounding boxes')
                sm = self.segmenter.segment_operations(self.local.source, ops)
                em = self.segmenter.segment_operations(image, ops)
                for i, b in enumerate(boxes, 1):
                    mask |= corrected_box_mask(sm[i], em[i], b, mask.shape)[0]
                mask |= change_support(self.local.source, image, boxes)[0]
                for m in accepted_masks:
                    mask |= m
                mask = morph(mask, round(0.02 * min(mask.shape)))
                skip = anchoring.mode(lineage, plan, ground, mask)
            except Exception:
                skip = 'sam_or_mask_failed'
        return (anchoring.compose(self.local.source, image, mask, skip), skip, mask)

    def _write_final(self, final, mode, mask):
        save(self.local.folder / 'anchor_mask.png', mask.astype('uint8') * 255)
        save(self.local.folder / 'final.png', final)
        self.local.trace['anchor'] = {'mode': mode, 'mask_area': float(mask.mean())}
        self.local.trace['final_sha256'] = sha(self.local.folder / 'final.png')
        self.local.trace['health']['final_generated'] = True
        refresh_health(self.local.trace)
        write(self.local.folder / 'trajectory.json', self.local.trace)
        return self.local.folder / 'final.png'

    def _direct_fallback(self):
        """Select between two direct edits without treating an invalid plan as all-pass."""
        images = {
            name: self.generate(name, self.local.source, self.local.instruction, offset)
            for name, offset in direct_offsets(self.config)
        }
        pair = comparison_order(self.local.case_id, ['direct_0', 'direct_1'])
        chosen = 'direct_0'
        comparison = {'status': 'failed'}
        extra_reason = None
        try:
            result = self.call(
                'compare',
                verification.render_compare(self.prompts['compare'], self.local.instruction, None),
                [self.local.source, *[images[name] for name in pair]], compare_result,
            )
            chosen = pair[0 if result['winner'] == 'A' else 1]
            comparison = {'status': 'ok', 'chosen': chosen, **result}
        except (ParseFailure, PendingCase) as error:
            comparison = {'status': 'failed', 'error_type': type(error).__name__,
                          'error': str(error), 'fallback': 'direct_0'}
            extra_reason = 'direct_comparison_unavailable'
        self.local.trace['degraded_selection'] = {
            'reason': 'decomposition_invalid_after_retries', 'chosen_candidate': chosen,
            'comparison': comparison, 'degradation_reason': extra_reason,
        }
        self.local.trace['exploration_selection'] = {'status': 'skipped_plan_failed'}
        self.local.trace['refinement_selection'] = {'status': 'skipped_plan_failed'}
        self.local.trace['refocus'] = {'status': 'skipped_plan_failed'}
        self.local.trace['repair'] = [
            {'attempt': attempt, 'accepted': False, 'reason': 'skipped_plan_failed'}
            for attempt in (1, 2)
        ]
        mask = np.zeros(self.local.source.shape[:2], bool)
        return self._write_final(images[chosen], 'planner_invalid', mask)

    def run(self, source_path, instruction, case_id=0):
        """Run or resume one case, preserving physical-work audit records."""
        self.local.folder = Path(self.config['output_dir']) / str(case_id)
        self.local.folder.mkdir(parents=True, exist_ok=True)
        self.local.case_id, self.local.source, self.local.instruction = (
            case_id,
            rgb(source_path),
            instruction
        )
        self.local.cache = Cache(self.local.folder / 'cache')
        trace = {
            'case_id': case_id,
            'source_sha256': sha(source_path),
            'instruction': instruction,
            'generations': [],
            'generation_attempts': [],
            'judgments': [],
            'api_calls': [],
            'multi_step': [],
            'repair': [],
            'plan_failed': False,
            'multi_step_plan_failed': False,
            'health': initial_health(),
        }
        # Rebuild decisions from caches, retaining the physical work already paid for.
        previous = [
            p for p in (
                self.local.folder / 'trajectory.json',
                self.local.folder / 'trajectory.pending.json'
            ) if p.exists()
        ]
        if previous:
            latest = max(
                previous,
                key=lambda p: (p.stat().st_mtime_ns, p.name == 'trajectory.json')
            )
            saved = json.loads(latest.read_text(encoding='utf-8'))
            if any((saved.get(k) != trace[k] for k in ('case_id', 'source_sha256', 'instruction'))):
                raise ValueError(
                    (
                        'Existing trajectory belongs to different case inputs; use a '
                        'new output directory'
                    )
                )
            for key in ('generation_attempts', 'judgments', 'api_calls'):
                records = saved.get(key, [])
                if not isinstance(records, list):
                    raise ValueError(f'Invalid trajectory records: {key}')
                trace[key] = records
        self.local.trace = trace
        refresh_health(trace)
        write(self.local.folder / 'trajectory.pending.json', trace)
        # Thread-local forwarding permits concurrent cases without changing request semantics.
        planned = planning.plan(self, self.prompts, self.local.source, instruction)
        self.local.trace['planning'] = planned
        self.local.trace['plan_failed'] = planned['plan_failed']
        self.local.trace['multi_step_plan_failed'] = planned['multi_step_plan_failed']
        refresh_health(self.local.trace)
        write(self.local.folder / 'trajectory.pending.json', self.local.trace)
        if planned['plan_failed']:
            return self._direct_fallback()
        plan = planned['decomposition']
        questions = (planned['preservation_questions'] or []) if not planned['multi_step_plan_failed'] else []
        images = {}
        priors = {}
        texts = {name: instruction for name, _ in direct_offsets(self.config)}
        texts.update(dict(enhanced_instructions(planned['enhanced_instruction'], questions)))
        for name, text in texts.items():
            if text is not None:
                images[name] = self.generate(
                    name,
                    self.local.source,
                    text,
                    self.config['offsets'][name]
                )
        if not planned['multi_step_plan_failed'] and planned['steps']:
            images['multi_step'] = self.run_multi_step_decomposition(plan, planned['steps'])
            save(self.local.folder / 'candidates/multi_step.png', images['multi_step'])
        for name, image in images.items():
            priors[name] = self.verify(image, plan)
        first = self.select(images, priors, plan, 'exploration_selection')
        focused = refocus.instruction(plan, first['edit_scores'], instruction)
        self.local.trace['refocus'] = focused
        if focused['status'] != 'skipped_all_pass':
            for name in ('refocus_0', 'refocus_1'):
                images[name] = self.generate(
                    name,
                    self.local.source,
                    focused['instruction'],
                    self.config['offsets'][name]
                )
                priors[name] = self.verify(images[name], plan)
        second = self.select(images, priors, plan, 'refinement_selection', first)
        lineage = second['chosen_candidate']
        current = images[lineage]
        answers = second['answers']
        initial = dict(answers)
        # Warm the judgment cache for the pre-repair preservation check reused below.
        self.preservation(current, questions)
        accepted_masks = []
        for attempt in (1, 2):
            target = repair.target_for(plan, initial, answers, attempt)
            if target is None:
                self.local.trace['repair'].append(
                    {'attempt': attempt, 'reason': 'skipped_no_target', 'accepted': False}
                )
                continue
            mask, status = self.prepare_repair(current, target)
            record = {'attempt': attempt, 'target': target['id'], 'status': status}
            if status != 'ready':
                self.local.trace['repair'].append({**record, 'accepted': False, 'reason': status})
                continue
            save(self.local.folder / f'repair/mask{attempt}.png', mask.astype('uint8') * 255)
            text = self.prompts['repair_edit'].replace(
                '{explicit_text}',
                target['explicit_text']
            ).strip()
            generated = self.generate(
                f'repair{attempt}',
                current,
                text,
                self.config['offsets']['repair'][attempt - 1],
                'repair'
            )
            proposal = repair_composite(current, generated, mask)[0]
            save(self.local.folder / f'repair/proposal{attempt}.png', proposal)
            verification_failed = None
            try:
                prior = self.verify(proposal, plan, 'repair_verifier', True)
                review = self.targeted(proposal, plan, prior, role='repair_targeted_verifier')
            except ParseFailure as error:
                verification_failed = str(error)
            before = self.preservation(current, questions)
            after = self.preservation(proposal, questions)
            if verification_failed is None:
                decision = repair.accept(plan, answers, review['answers'], questions, before, after)
            else:
                decision = {
                    'accepted': False,
                    'reason': 'verification_or_registration_failed',
                    'answers_after': answers,
                    'error': verification_failed
                }
            if decision['accepted']:
                current = proposal
                accepted_masks.append(mask)
            answers = decision['answers_after']
            self.local.trace['repair'].append(
                {
                    **record,
                    **decision,
                    'mask_area': float(mask.mean()),
                    'guard_before': before,
                    'guard_after': after
                }
            )
        final, mode, mask = self.anchor(current, lineage, plan, accepted_masks)
        if not mode:  # A local composite was actually produced.
            final = self._review_anchor(current, final, plan, answers)
        return self._write_final(final, mode, mask)

    def _review_anchor(self, preanchor, composite, plan, before):
        # The regression check is independent, even if the composite equals a prior candidate.
        main_cache = self.local.cache
        self.local.cache = Cache(self.local.folder / 'cache' / 'anchor_review')
        trace = self.local.trace
        trace['anchor_review'] = {'status': 'pending'}
        try:
            selected, result = anchor_review.review(
                self, self.prompts, self.local.source, preanchor, composite,
                self.local.instruction, plan, before,
            )
        except (PendingCase, Exception) as error:
            trace['anchor_review']['error'] = str(error)
            write(self.local.folder / 'trajectory.pending.json', trace)
            raise
        finally:
            self.local.cache = main_cache
        trace['anchor_review'] = {'status': 'complete', **result}
        return selected
