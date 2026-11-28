from ..validation import preserve_instruction


def enhanced_instructions(explicit, questions):
    return [
        ('explicit', explicit),
        ('explicit_preserve', preserve_instruction(explicit, questions or []))
    ]
