"""Unified editor backend registry and factory for C3-Edit Agent."""

from .base import BaseEditor, edit_prompt, exact_size, prepare_condition
from .flux_local import FluxLocalEditor
from .openai_api import APIEditor
from .qwen_local import QwenEditorPool

DEFAULT_BACKEND = 'qwen_local'
SUPPORTED_BACKENDS = ('qwen_local', 'flux_local', 'openai_api', 'openrouter_images')


def create_editor(config):
    backend = config.get('backend', DEFAULT_BACKEND)
    if backend == 'qwen_local':
        return QwenEditorPool(config)
    if backend == 'flux_local':
        return FluxLocalEditor(config)
    if backend in ('openai_api', 'openrouter_images'):
        return APIEditor(config)
    raise ValueError(f'Unknown editor backend: {backend}')


__all__ = [
    'APIEditor',
    'BaseEditor',
    'DEFAULT_BACKEND',
    'FluxLocalEditor',
    'QwenEditorPool',
    'SUPPORTED_BACKENDS',
    'create_editor',
    'edit_prompt',
    'exact_size',
    'prepare_condition',
]
