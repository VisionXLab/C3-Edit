"""Serialized local FLUX.2-klein diffusion editor backend."""

import threading
from pathlib import Path
import numpy as np

from .base import BaseEditor, edit_prompt, prepare_condition
from ..registration import register_to_condition
from ..utils import align, save


class FluxLocalEditor(BaseEditor):

    def __init__(self, config):
        self.config, self.pipeline = (config, None)
        self.lock = threading.Lock()

    def generate(self, source, instruction, seed, destination):
        """Generate, register and save one edit while holding the editor lock."""
        import torch
        from diffusers import Flux2KleinPipeline
        with self.lock:
            if self.pipeline is None:
                self.pipeline = Flux2KleinPipeline.from_pretrained(
                    self.config['model_path'],
                    torch_dtype=getattr(torch, self.config['dtype']),
                    device_map=self.config['device_map'],
                    local_files_only=True,
                )
            condition = prepare_condition(source, self.config['target_pixels'])
            with torch.inference_mode():
                raw = self.pipeline(
                    image=condition,
                    prompt=edit_prompt(instruction),
                    width=condition.width,
                    height=condition.height,
                    num_inference_steps=self.config['num_inference_steps'],
                    guidance_scale=self.config['guidance_scale'],
                    generator=torch.Generator(device='cuda').manual_seed(seed),
                    num_images_per_prompt=1,
                ).images[0]
            raw_path = Path(destination).with_name(Path(destination).stem + '_raw.png')
            save(raw_path, np.asarray(raw))
            registered, details = register_to_condition(np.asarray(condition), np.asarray(raw))
            output = align(source, registered)
            save(destination, output)
            return (
                output,
                {
                    'backend': 'flux_local',
                    'seed': seed,
                    'instruction': instruction,
                    'prompt': edit_prompt(instruction),
                    'raw_path': str(raw_path),
                    'registration': details,
                },
            )
