"""Progressive execution decisions and deterministic writeback."""

from ..compositing import detail_transfer, feather_composite


def retry_needed(results, used_retries, budget=2):
    return used_retries < budget and any((row.get('answer') == 'No' for row in results))


def retained(first_score, retry_score=None):
    return 'retry' if retry_score is not None and retry_score > first_score else 'first'


def writeback_mode(kind, classification=None, mask=None):
    if kind in ('whole_image_tone', 'whole_image_other'):
        return kind
    if not classification or classification.get('status') != 'ok':
        return 'classification_failed'
    if any((e['category'] in ('TONE_GLOBAL', 'GLOBAL_OTHER') for e in classification['edits'])):
        return 'classification_global'
    if mask is not None and mask.mean() > 0.9:
        return 'mask_global'
    return 'local'


def writeback(source, previous, generated, mode, mask):
    if mode == 'whole_image_tone':
        return detail_transfer(source, generated)
    if mode == 'local':
        return feather_composite(previous, generated, mask)[0]
    return generated.copy()
