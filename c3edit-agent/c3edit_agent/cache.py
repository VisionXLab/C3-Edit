"""Content-addressed storage for successful and terminal judgments."""

from pathlib import Path
from .utils import digest, read, write


class Cache:

    def __init__(self, directory):
        self.directory = Path(directory)

    def put(self, signature, value):
        """Store an accepted result under its content signature."""
        write(self.directory / (digest(signature) + '.json'),
              {'signature': signature, 'value': value})

    def get_or_compute(self, signature, function, *, reusable=None, bypass=False):
        path = self.directory / (digest(signature) + '.json')
        if path.exists() and not bypass:
            value = read(path)
            if value['signature'] != signature:
                raise RuntimeError('Cache signature mismatch')
            if reusable is None or reusable(value['value']):
                return value['value']
        value = function()
        if reusable is None or reusable(value):
            self.put(signature, value)
        return value
