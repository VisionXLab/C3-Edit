"""OpenAI/OpenRouter-compatible Image API editor backend."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from .base import BaseEditor, edit_prompt, prepare_condition
from ..llm_client import PendingCase
from ..registration import register_to_condition
from ..utils import align, digest, save

RATIOS = ('1:1', '1:2', '1:4', '2:1', '2:3', '3:2', '3:4', '4:1',
          '4:3', '4:5', '5:4', '9:16', '16:9')


def post(endpoint, key, payload, timeout):
    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


class APIEditor(BaseEditor):
    def __init__(self, config, transport=None):
        self.config = config
        self.transport = transport or post
        concurrency = int(config.get('max_concurrency', 1))
        if concurrency < 1:
            raise ValueError('editor.max_concurrency must be positive')
        self.semaphore = threading.BoundedSemaphore(concurrency)
        if int(config.get('attempts', 1)) < 1:
            raise ValueError('editor.attempts must be positive')
        if config.get('resolution', '1K') not in ('1K', '2K'):
            raise ValueError('This adapter supports resolution 1K or 2K')

    def generate(self, source, instruction, seed, destination):
        config = self.config
        key = os.environ.get(config['api_key_env'])
        if not key and self.transport is post:
            raise RuntimeError(f"Missing editor credential: {config['api_key_env']}")
        condition = prepare_condition(source, config.get('target_pixels', 1048576))
        buffer = io.BytesIO()
        condition.save(buffer, format='PNG')
        ratio = condition.width / condition.height
        aspect = min(RATIOS, key=lambda s: abs(np.log(
            (int(s.split(':')[0]) / int(s.split(':')[1])) / ratio)))
        payload = {
            'model': config['model'], 'prompt': edit_prompt(instruction), 'n': 1,
            'resolution': config.get('resolution', '1K'), 'aspect_ratio': aspect, 'seed': seed,
            'input_references': [{'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()}}],
        }
        if config.get('provider'):
            payload['provider'] = config['provider']
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        ledger = destination.with_suffix('.api.jsonl')
        request_hash = digest(payload)
        response = None
        with self.semaphore:
            for attempt in range(int(config.get('attempts', 1))):
                event = {'started_at': datetime.now(timezone.utc).isoformat(),
                         'attempt': attempt + 1, 'endpoint': config['endpoint'],
                         'model': config['model'], 'request_sha256': request_hash, 'seed': seed}
                started = time.monotonic()
                retry = False
                try:
                    response = self.transport(config['endpoint'], key, payload, config.get('timeout', 300))
                    if not isinstance(response, dict):
                        raise ValueError('Image API response must be an object')
                    event.update(status='ok', usage=response.get('usage'),
                                 response_id=response.get('id'))
                except urllib.error.HTTPError as error:
                    try:
                        body = error.read().decode('utf-8', errors='replace')[:16384]
                    except Exception:
                        body = '<response body unavailable>'
                    event.update(status='http_error', error_type=type(error).__name__,
                                 http_status=error.code, http_reason=str(error.reason), response_body=body)
                    retry = error.code in (429, 500, 502, 503, 504)
                except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
                    event.update(status='transport_error', error_type=type(error).__name__, error=str(error))
                    retry = True
                except Exception as error:
                    event.update(status='response_error', error_type=type(error).__name__, error=str(error))
                finally:
                    event['elapsed_seconds'] = time.monotonic() - started
                    if key:
                        event = json.loads(json.dumps(event).replace(key, '[REDACTED]'))
                    with ledger.open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(event, ensure_ascii=False) + '\n')
                if event['status'] == 'ok':
                    break
                if not retry or attempt + 1 == int(config.get('attempts', 1)):
                    error = PendingCase(f"Image editor: {event.get('http_status', event['status'])}")
                    error.details = event
                    raise error
                time.sleep(config.get('backoff', 2) * 2 ** attempt)
        # Preserve the received bytes before decoding or alignment, including failed outputs.
        try:
            data = response['data']
            if len(data) != 1:
                raise ValueError('Expected exactly one output image')
            blob = base64.b64decode(data[0]['b64_json'], validate=True)
            response_path = destination.with_name(destination.stem + '_response.image')
            response_path.write_bytes(blob)
            with Image.open(io.BytesIO(blob)) as image:
                raw = np.array(image.convert('RGB'))
            raw_path = destination.with_name(destination.stem + '_raw.png')
            save(raw_path, raw)
            resized = align(np.asarray(condition), raw)
            registered, registration = register_to_condition(np.asarray(condition), resized)
            output = align(source, registered)
            save(destination, output)
        except Exception as cause:
            error = PendingCase(f'Image editor output unusable: {cause}')
            error.details = {'status': 'invalid_image', 'error_type': type(cause).__name__,
                             'error': str(cause), 'request_sha256': request_hash,
                             'api_ledger': str(ledger)}
            raise error from cause
        return output, {
            'backend': config.get('backend', 'openai_api'), 'seed': seed, 'instruction': instruction,
            'prompt': payload['prompt'], 'raw_path': str(raw_path),
            'response_path': str(response_path), 'registration': registration,
            'requested_aspect_ratio': aspect, 'returned_size': [raw.shape[1], raw.shape[0]],
            'aligned_to_condition_size': [condition.width, condition.height],
            'request_sha256': request_hash, 'response_sha256': hashlib.sha256(blob).hexdigest(),
            'api_calls': [json.loads(s) for s in ledger.read_text(encoding='utf-8').splitlines() if s],
        }
