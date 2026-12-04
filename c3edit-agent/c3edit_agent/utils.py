"""Read, hash, align and atomically write image and JSON artifacts."""

import hashlib
import json
import os
import threading
from pathlib import Path
import numpy as np
from PIL import Image
_write_lock = threading.Lock()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB')).copy()


def align(source, edited):
    h, w = source.shape[:2]
    eh, ew = edited.shape[:2]
    if abs(w / h - ew / eh) / (w / h) > 0.1:
        raise ValueError('invalid_aspect_ratio')
    return edited if edited.shape == source.shape else np.asarray(
        Image.fromarray(edited).resize((w, h), Image.Resampling.BICUBIC)
    ).copy()


def save(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(temp, format='PNG')
    temp.replace(path)


def write(path, data):

    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock:
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=convert) + '\n',
                        encoding='utf-8')
        temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
