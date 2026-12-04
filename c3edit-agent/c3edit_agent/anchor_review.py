"""Select the delivered image after a local source-pixel composite."""

from . import verification
from .validation import ground_result


def review(client, prompts, source, preanchor, composite, instruction, plan, before):
    """Apply the scope check and then the regression check."""
    prompt = prompts['anchor_scope_review'].replace('{final_instruction}', instruction)
    scope = client.call('anchor_ground', prompt, [source, preanchor], ground_result)
    result = {'scope_check': scope, 'before_answers': dict(before), 'regression_flipped': []}
    if scope['scope'] == 'global':
        result['decision'] = 'revert_global'
        return preanchor, result

    base = verification.base(client, prompts, source, composite, instruction, plan,
                             role='base_verifier', strict_parse=True)
    targeted = verification.targeted(client, prompts, source, composite, instruction, plan,
                                   base, role='targeted_verifier', strict_parse=True)
    after = targeted['answers']
    flipped = sorted(key for key, answer in before.items()
                     if answer == 'Yes' and after.get(key, 'No') != 'Yes')
    result.update(base=base, review=targeted, regression_flipped=flipped,
                  decision='revert_regress' if flipped else 'keep_anchor')
    return (preanchor if flipped else composite), result
