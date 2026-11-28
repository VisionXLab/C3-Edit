"""Grounding precedes global-scope skip, except progressive lineage."""

from .compositing import feather_composite


def mode(lineage, plan, grounding=None, mask=None, mask_error=False):
    if lineage == 'progressive':
        return 'progressive_lineage'
    if (
        plan and plan.get('status', 'ok') == 'ok' and any(
            (e['scope'] == 'global' for e in plan['edits'])
        )
    ):
        return 'planner_global'
    if not grounding or grounding.get('status') != 'ok':
        return 'grounding_failed'
    if grounding['grounding']['scope'] == 'global':
        return 'grounding_global'
    if mask_error:
        return 'sam_or_mask_failed'
    if mask is not None and mask.mean() > 0.9:
        return 'mask_global'
    return ''


def compose(source, edited, mask, skip):
    return edited.copy() if skip else feather_composite(source, edited, mask)[0]
