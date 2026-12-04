"""Role-specific request protocols; reasoning strength is always service default."""

import base64
import hashlib
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from PIL import Image
from .errors import ParseFailure, PendingCase
from .utils import digest


def extract(content, parse_info=None):
    if isinstance(content, list):
        content = ''.join((x.get('text', '') for x in content if isinstance(x, dict)))
    if not isinstance(content, str) or not content.strip():
        raise ValueError('Empty model content')
    text = content.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        if not error.msg.startswith('Invalid control character'):
            raise
        value = json.loads(text, strict=False)
        if parse_info is not None:
            parse_info['parsed_lenient'] = True
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def image_url(array, long_edge, quality=95):
    image = Image.fromarray(array)
    image.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, 'JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode()


class Client:

    def __init__(self, config, emit=lambda event: None, transport=None):
        self.config, self.emit, self.transport = (config, emit, transport or self.post)
        self.lock = threading.Lock()
        self.totals = defaultdict(lambda: {'calls': 0, 'missing': 0, 'reasoning': []})

    def begin_batch(self):
        with self.lock:
            self.totals.clear()

    def observe(self, role, usage):
        with self.lock:
            total = self.totals[role]
            total['calls'] += 1
            details = (usage or {}).get('completion_tokens_details') or {}
            tokens = details.get('reasoning_tokens')
            if usage is None or tokens is None:
                total['missing'] += 1
            else:
                total['reasoning'].append(tokens)

    def finish_batch(self):
        # Usage is accounting data, never a quality gate or a stopping condition.
        return dict(self.totals)

    @staticmethod
    def post(endpoint, key, payload, timeout):
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode(),
            method='POST',
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def retry_call(self, role, prompt, images, validator, *, logical_attempt, max_requests=None,
                   **unused):
        """Issue a new logical request without changing its role-specific payload."""
        return self.call(role, prompt, images, validator, logical_attempt=logical_attempt,
                         max_requests=max_requests)

    def call(self, role, prompt, images, validator, *, logical_attempt=0, max_requests=None):
        """Send a role-specific request and validate responses under its retry policy."""
        settings = self.config['roles'][role]
        api = self.config['api']
        key = os.environ.get(api['api_key_env'])
        if not key and self.transport == self.post:
            raise RuntimeError('Missing API credential environment variable')
        content = [{'type': 'text', 'text': prompt}] + [
            {
                'type': 'image_url',
                'image_url': {
                    'url': image_url(im, settings['long_edge'], settings.get('jpeg_quality', 95))
                }
            } for im in images
        ]
        parse_failures = 0
        attempts = settings['attempts'] if max_requests is None else min(
            settings['attempts'], max_requests
        )
        for attempt in range(attempts):
            payload = {
                'model': api['model'],
                'temperature': settings['temperatures'][
                    min(attempt, len(settings['temperatures']) - 1)
                ],
                'max_tokens': settings.get('max_tokens', 8192),
                'response_format': {'type': 'json_object'},
                'messages': [{'role': 'user', 'content': content}]
            }
            started = time.monotonic()
            event = {
                'role': role,
                'attempt': attempt + 1,
                'prompt': prompt,
                'prompt_sha256': digest(prompt),
                'image_pixels_sha256': [
                    hashlib.sha256(im.tobytes()).hexdigest() for im in images
                ],
                'request_sha256': digest(payload),
                'model': api['model'],
                'request_settings': {
                    **settings,
                    'temperature': payload['temperature'],
                    'max_tokens': payload['max_tokens']
                }
            }
            if logical_attempt:
                event['logical_attempt'] = logical_attempt
            if max_requests is not None:
                event['max_requests'] = max_requests
            retry = False
            try:
                response = self.transport(api['endpoint'], key, payload, settings['timeout'])
                choice = response['choices'][0]
                event.update(usage=response.get('usage'), finish_reason=choice.get('finish_reason'))
                self.observe(role, response.get('usage'))
                if settings['length_veto'] and choice.get('finish_reason') == 'length':
                    raise ValueError('Truncated completion')
                value = validator(extract(choice['message']['content'], parse_info=event))
                event.update(status='ok', result=value)
                return value
            except (ValueError, KeyError, TypeError, IndexError) as error:
                event.update(status='parse_error', error=str(error))
                parse_failures += 1
                retry = parse_failures <= settings['parse_retries']
                if role == 'preservation_questions':
                    retry = attempt + 1 < 2
                if not retry or attempt + 1 == attempts:
                    raise ParseFailure(str(error)) from error
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
                event.update(status='transport_error', error=type(error).__name__)
                http = isinstance(error, urllib.error.HTTPError)
                transient = not http or error.code in (429, 500, 502, 503, 504)
                retry = settings.get('retry_any', False) or (
                    transient and (settings['retry_network'] or http)
                )
                if not retry or attempt + 1 == attempts:
                    raise PendingCase(f'{role}: {type(error).__name__}') from error
            except Exception as error:
                event.update(status='parse_error', error=type(error).__name__)
                if not settings.get('retry_any', False) or attempt + 1 == attempts:
                    raise ParseFailure(str(error)) from error
                retry = True
            finally:
                event['elapsed_seconds'] = time.monotonic() - started
                self.emit(event)
            if retry:
                time.sleep(
                    settings.get('backoff', 1) * (2 ** attempt if settings['length_veto'] else 1)
                )
        raise ParseFailure('Request attempts exhausted')
