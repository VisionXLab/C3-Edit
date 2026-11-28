from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator


_request_semaphore: threading.BoundedSemaphore | None = None


def configure_global_api_concurrency(max_concurrency: int | None) -> None:
    """Set the process-wide limit for concurrent outbound API requests."""
    global _request_semaphore
    if max_concurrency is None:
        _request_semaphore = None
        return
    if max_concurrency <= 0:
        raise ValueError("api.global_max_concurrency must be positive")
    _request_semaphore = threading.BoundedSemaphore(max_concurrency)


@contextmanager
def api_request_slot() -> Iterator[None]:
    """Acquire one shared API slot for the duration of an HTTP request."""
    semaphore = _request_semaphore
    if semaphore is None:
        yield
        return
    with semaphore:
        yield

# Isolate providers and credentials without storing or logging raw API keys.
import hashlib
import urllib.error


class ProviderCircuitOpen(urllib.error.URLError):
    """No HTTP request was sent because this provider repeatedly returned 403."""


_circuit_lock = threading.Lock()
_circuits: dict[tuple[str, str], dict] = {}
_FORBIDDEN_THRESHOLD = 3


@contextmanager
def provider_request(endpoint: str, api_key: str) -> Iterator[None]:
    key = (endpoint, hashlib.sha256(api_key.encode()).hexdigest())
    with _circuit_lock:
        state = _circuits.setdefault(key, {"consecutive_403": 0, "open": False})
        if state["open"]:
            raise ProviderCircuitOpen(
                f"API requests stopped: {endpoint} returned HTTP 403 "
                f"{_FORBIDDEN_THRESHOLD} consecutive times; fix access/quota and restart."
            )
    try:
        yield
    except urllib.error.HTTPError as exc:
        with _circuit_lock:
            if exc.code == 403:
                state["consecutive_403"] += 1
                if state["consecutive_403"] >= _FORBIDDEN_THRESHOLD and not state["open"]:
                    state["open"] = True
                    print(f"[API STOP] {endpoint}: {_FORBIDDEN_THRESHOLD} consecutive HTTP 403 responses. "
                          "Pending requests to this endpoint/key will be skipped; "
                          "in-flight requests may finish. Other providers continue.", flush=True)
            elif not state["open"]:
                state["consecutive_403"] = 0
        raise
    else:
        with _circuit_lock:
            if not state["open"]:
                state["consecutive_403"] = 0
