"""Independent Qwen replicas; only cross-case request scheduling is parallel."""
from pathlib import Path
from queue import Queue
import threading
import time

import numpy as np

from .base import BaseEditor, edit_prompt, prepare_condition
from ..registration import register_to_condition
from ..utils import align, save


class QwenEditorPool(BaseEditor):
    def __init__(self, config):
        self.config = config
        devices = config.get('devices', ['cuda:0'])
        if (not isinstance(devices, list) or not devices or
                any(not isinstance(d, str) or not d.startswith('cuda:') or
                    not d[5:].isdigit() for d in devices) or
                len(set(devices)) != len(devices)):
            raise ValueError('devices must be unique explicit cuda:N devices')
        self.available = Queue()
        for device in devices:
            self.available.put(device)
        self.pipelines = {}
        # Serial loading avoids simultaneous host-RAM spikes. Per-device leases
        # protect the entire stateful diffusion call, including its KV cache.
        self.load_lock = threading.Lock()
        self.registration_lock = threading.Lock()

    def _render(self, device, condition, prompt, seed):
        import torch
        from diffusers import QwenImage21Pipeline
        with torch.cuda.device(device):
            with self.load_lock:
                if device not in self.pipelines:
                    pipe = QwenImage21Pipeline.from_pretrained(
                        self.config['model_path'], dtype=torch.bfloat16,
                        local_files_only=True).to(device)
                    if len(pipe.config.sample_sigmas or []) != 8:
                        raise ValueError('Qwen Turbo checkpoint must contain eight sample sigmas')
                    self.pipelines[device] = pipe
            pipe = self.pipelines[device]
            steps = []
            def callback(pipeline, index, timestep, kwargs):
                steps.append(index)
                return kwargs
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.inference_mode():
                raw = pipe(
                    image=condition.convert('RGBA'), prompt=prompt,
                    width=condition.width, height=condition.height,
                    output_resolution=1024, true_cfg_scale=1.0,
                    use_kv_cache=True, num_images_per_prompt=1,
                    generator=torch.Generator('cpu').manual_seed(seed),
                    callback_on_step_end=callback).images[0]
            torch.cuda.synchronize(device)
            if len(steps) != 8:
                raise RuntimeError(f'Expected eight actual steps, got {len(steps)}')
            return np.asarray(raw.convert('RGB')), {
                'device': device, 'actual_steps': len(steps),
                'sample_sigmas': list(pipe.config.sample_sigmas),
                'pipeline_seconds': time.perf_counter() - started,
                'generator_device': 'cpu', 'use_kv_cache': True,
                'true_cfg_scale': 1.0,
            }

    def generate(self, source, instruction, seed, destination):
        condition = prepare_condition(source, self.config.get('target_pixels', 1048576))
        prompt = edit_prompt(instruction)
        queued = time.perf_counter()
        device = self.available.get()
        wait_seconds = time.perf_counter() - queued
        try:
            raw, info = self._render(device, condition, prompt, seed)
        finally:
            self.available.put(device)
        destination = Path(destination)
        raw_path = destination.with_name(destination.stem + '_raw.png')
        save(raw_path, raw)
        # Native Qwen dimensions floor to its VAE multiple (e.g. 1360 -> 1344).
        # Match the API backend: align to condition before conservative registration.
        resized = align(np.asarray(condition), raw)
        with self.registration_lock:
            registered, registration = register_to_condition(np.asarray(condition), resized)
        output = align(source, registered)
        save(destination, output)
        return output, {
            **info, 'backend': 'qwen_local', 'seed': seed,
            'instruction': instruction, 'prompt': prompt,
            'raw_path': str(raw_path), 'registration': registration,
            'queue_seconds': wait_seconds,
            'returned_size': [raw.shape[1], raw.shape[0]],
            'condition_size': [condition.width, condition.height],
        }
