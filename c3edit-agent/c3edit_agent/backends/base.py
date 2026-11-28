"""Shared base interface and image conditioning utilities for editor backends."""

from abc import ABC, abstractmethod
import math
from PIL import Image


def edit_prompt(instruction):
    return (
        'Edit the provided image according to the instruction below. '
        'Preserve all unrelated content, identity, layout, camera '
        'viewpoint, and visual style as much as possible. Return '
        'only the edited image, with no explanatory '
        'text.\n\nInstruction: '
    ) + instruction.strip()


def exact_size(w, h, target=1048576, multiple=16):
    scale = math.sqrt(target / (w * h))
    return (
        max(multiple, int(w * scale) // multiple * multiple),
        max(multiple, int(h * scale) // multiple * multiple),
    )


def prepare_condition(array, target=1048576):
    image = Image.fromarray(array).convert('RGB')
    w, h = exact_size(*image.size, target)
    resample = (
        Image.Resampling.LANCZOS
        if w * h < image.width * image.height
        else Image.Resampling.BICUBIC
    )
    return image.resize((w, h), resample)


class BaseEditor(ABC):
    """Abstract interface implemented by all C3-Edit Agent image editor backends."""

    @abstractmethod
    def generate(self, source, instruction, seed, destination):
        """Generate, register, and save one edited image, returning (rgb_array, metadata)."""
