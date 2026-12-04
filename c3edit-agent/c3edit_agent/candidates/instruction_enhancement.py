from ..validation import preserve_instruction


def enhanced_instructions(enhanced, questions):
    return [
        ('instruction_enhancement', enhanced),
        ('instruction_enhancement_preserve', preserve_instruction(enhanced, questions or []))
    ]
