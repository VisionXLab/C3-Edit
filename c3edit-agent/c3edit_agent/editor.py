"""Compatibility facade re-exporting unified editor backends."""

from .backends import (
    APIEditor,
    BaseEditor,
    DEFAULT_BACKEND,
    FluxLocalEditor,
    FluxLocalEditor as Editor,
    QwenEditorPool,
    SUPPORTED_BACKENDS,
    create_editor,
    edit_prompt,
    exact_size,
    prepare_condition,
)

__all__ = [
    'APIEditor',
    'BaseEditor',
    'DEFAULT_BACKEND',
    'Editor',
    'FluxLocalEditor',
    'QwenEditorPool',
    'SUPPORTED_BACKENDS',
    'create_editor',
    'edit_prompt',
    'exact_size',
    'prepare_condition',
]
